from uuid import uuid4

import pytest

from app.answering.application.dto_models import (
    AnswerRequest,
    ChatRole,
    ChatTurn,
)
from app.answering.application.exceptions import (
    AnsweringError,
    InvalidQuestionError,
)
from app.answering.application.use_cases.answer_question import (
    AnswerQuestionUseCase,
    _NO_CONTEXT_ANSWER,
)
from app.answering.infrastructure.persistence.in_memory_history import (
    InMemoryConversationHistoryRepository,
)
from app.model_access.exceptions import ModelProviderError
from app.model_access.generation.models import (
    GenerationParameters,
    GenerationRequest,
    GenerationResult,
    GenerationRole,
)
from app.retrieval.application.dto_models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunkDTO,
)
from app.retrieval.application.exceptions import RetrievalStorageError


class StubRetriever:
    def __init__(
        self,
        *,
        chunks: tuple[RetrievedChunkDTO, ...] = (),
        formatted_context: str = "",
        error: Exception | None = None,
    ) -> None:
        self._chunks = chunks
        self._formatted_context = formatted_context
        self._error = error
        self.queries: list[RetrievalQuery] = []

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.queries.append(query)
        if self._error is not None:
            raise self._error
        return RetrievalResult(
            query=query.query_text,
            chunks=self._chunks,
            formatted_context=self._formatted_context,
        )


class StubGenerator:
    def __init__(
        self,
        *,
        responses: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._responses = list(responses or ["Grounded answer [Source 1]."])
        self._error = error
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if self._error is not None:
            raise self._error
        content = self._responses.pop(0)
        return GenerationResult(
            content=content,
            model="qwen3.5:4b",
            finish_reason="stop",
        )


def _make_chunk(
    *,
    filename: str = "spec.pdf",
    content: str = "Relevant specification text.",
    page_numbers: tuple[int, ...] = (1, 3),
) -> RetrievedChunkDTO:
    return RetrievedChunkDTO(
        chunk_id=uuid4(),
        document_id=uuid4(),
        attempt_id=uuid4(),
        document_version=1,
        chunk_index=0,
        filename=filename,
        content=content,
        score=0.88,
        section_path="Overview",
        page_numbers=page_numbers,
        token_count=20,
    )


# ---------------------------------------------------------------------------
# A. Question validation and search parameter forwarding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_question", ["", "   ", "\n\t  "])
@pytest.mark.asyncio
async def test_answer_rejects_blank_question_without_calling_dependencies(
    raw_question: str,
) -> None:
    retriever = StubRetriever()
    generator = StubGenerator()
    history = InMemoryConversationHistoryRepository()
    use_case = AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=history,
    )
    blank_request = AnswerRequest.model_construct(
        question=raw_question,
        session_id="session-1",
    )

    with pytest.raises(InvalidQuestionError):
        await use_case.answer(blank_request)

    assert retriever.queries == []
    assert generator.requests == []
    assert await history.get_recent_turns("session-1", limit=10) == ()


@pytest.mark.asyncio
async def test_answer_returns_grounded_response_and_forwards_parameters() -> None:
    chunk = _make_chunk(filename="architecture.pdf", page_numbers=(2, 4))
    doc_ids = (uuid4(),)
    formatted_context = "[Source 1] | file=architecture.pdf | pages=2,4\nRelevant specification text."
    retriever = StubRetriever(
        chunks=(chunk,),
        formatted_context=formatted_context,
    )
    generator = StubGenerator(responses=["Retrieval uses pgvector [Source 1]."])
    history = InMemoryConversationHistoryRepository()
    params = GenerationParameters(temperature=0.1)

    use_case = AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=history,
        default_top_k=8,
        default_min_score=0.5,
        generation_parameters=params,
    )

    response = await use_case.answer(
        AnswerRequest(
            question="  How does retrieval work?  ",
            session_id="chat-1",
            document_ids=doc_ids,
        )
    )

    assert response.answer == "Retrieval uses pgvector [Source 1]."
    assert response.sources == (chunk,)
    assert response.formatted_sources == "* [Source 1] architecture.pdf (pages 2, 4)"
    assert response.is_grounded is True
    assert response.model_name == "qwen3.5:4b"

    assert len(retriever.queries) == 1
    assert retriever.queries[0] == RetrievalQuery(
        query_text="How does retrieval work?",
        top_k=8,
        min_score=0.5,
        document_ids=doc_ids,
    )

    assert len(generator.requests) == 1
    assert generator.requests[0].parameters == params
    assert formatted_context in generator.requests[0].messages[-1].content


# ---------------------------------------------------------------------------
# B. Conversation history and empty context fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_answer_passes_previous_turns_on_follow_up_and_skips_when_no_session() -> None:
    chunk = _make_chunk()
    retriever = StubRetriever(
        chunks=(chunk,),
        formatted_context="[Source 1] | file=spec.pdf\nRelevant specification text.",
    )
    generator = StubGenerator(
        responses=["First answer [Source 1].", "Follow-up answer [Source 1]."]
    )
    history = InMemoryConversationHistoryRepository()
    use_case = AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=history,
    )

    await use_case.answer(
        AnswerRequest(question="First question", session_id="chat-1")
    )
    await use_case.answer(
        AnswerRequest(
            question="Follow-up question",
            session_id="chat-1",
            top_k=3,
            min_score=0.7,
        )
    )

    second_messages = generator.requests[1].messages
    assert len(second_messages) == 4
    assert second_messages[1].role is GenerationRole.USER
    assert second_messages[1].content == "First question"
    assert second_messages[2].role is GenerationRole.ASSISTANT
    assert second_messages[2].content == "First answer [Source 1]."
    assert retriever.queries[1].top_k == 3
    assert retriever.queries[1].min_score == 0.7

    saved_turns = await history.get_recent_turns("chat-1", limit=10)
    assert len(saved_turns) == 4


@pytest.mark.asyncio
async def test_answer_returns_fallback_without_calling_llm_when_no_chunks_found() -> None:
    retriever = StubRetriever(chunks=(), formatted_context="")
    generator = StubGenerator()
    history = InMemoryConversationHistoryRepository()
    use_case = AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=history,
    )

    response = await use_case.answer(
        AnswerRequest(question="Unknown topic?", session_id="chat-empty")
    )

    assert response.answer == _NO_CONTEXT_ANSWER
    assert response.sources == ()
    assert response.formatted_sources == ""
    assert response.is_grounded is False
    assert response.model_name is None
    assert generator.requests == []

    saved_turns = await history.get_recent_turns("chat-empty", limit=10)
    assert saved_turns == (
        ChatTurn(role=ChatRole.USER, content="Unknown topic?"),
        ChatTurn(role=ChatRole.ASSISTANT, content=_NO_CONTEXT_ANSWER),
    )


# ---------------------------------------------------------------------------
# C. Error handling and propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_answer_propagates_retrieval_error_without_calling_generator() -> None:
    original_error = RetrievalStorageError("Database unavailable")
    retriever = StubRetriever(error=original_error)
    generator = StubGenerator()
    history = InMemoryConversationHistoryRepository()
    use_case = AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=history,
    )

    with pytest.raises(RetrievalStorageError) as exc_info:
        await use_case.answer(
            AnswerRequest(question="Valid question", session_id="chat-err")
        )

    assert exc_info.value is original_error
    assert generator.requests == []
    assert await history.get_recent_turns("chat-err", limit=10) == ()


@pytest.mark.asyncio
async def test_answer_propagates_generation_error_without_recording_history() -> None:
    original_error = ModelProviderError("Ollama unavailable")
    retriever = StubRetriever(
        chunks=(_make_chunk(),),
        formatted_context="[Source 1] | file=spec.pdf\nRelevant specification text.",
    )
    generator = StubGenerator(error=original_error)
    history = InMemoryConversationHistoryRepository()
    use_case = AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=history,
    )

    with pytest.raises(ModelProviderError) as exc_info:
        await use_case.answer(
            AnswerRequest(question="Valid question", session_id="chat-err")
        )

    assert exc_info.value is original_error
    assert await history.get_recent_turns("chat-err", limit=10) == ()
    
@pytest.mark.asyncio
async def test_answer_raises_when_generator_returns_empty_content() -> None:
    retriever = StubRetriever(
        chunks=(_make_chunk(),),
        formatted_context="[Source 1] | file=spec.pdf\nRelevant specification text.",
    )
    generator = StubGenerator(responses=["   "])
    history = InMemoryConversationHistoryRepository()
    use_case = AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=history,
    )
    with pytest.raises(AnsweringError, match="empty answer"):
        await use_case.answer(
            AnswerRequest(question="Valid question", session_id="chat-err")
        )
    assert await history.get_recent_turns("chat-err", limit=10) == ()