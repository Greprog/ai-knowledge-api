import logging

from app.answering.application.dto_models import (
    AnswerRequest,
    AnswerResponse,
    ChatRole,
    ChatTurn,
)
from app.answering.application.exceptions import (
    AnsweringError,
    InvalidQuestionError,
)
from app.answering.application.ports.repositories import (
    ConversationHistoryProtocol,
)
from app.answering.application.prompts import (
    build_answering_messages,
    format_sources_footer,
)
from app.model_access.generation.models import (
    GenerationParameters,
    GenerationRequest,
)
from app.model_access.generation.protocols import GenerationProtocol
from app.retrieval.application.dto_models import RetrievalQuery
from app.retrieval.application.ports.protocols import ContextRetrieverProtocol

logger = logging.getLogger(__name__)

_NO_CONTEXT_ANSWER = (
    "I could not find relevant information in the knowledge base "
    "to answer your question."
)

class AnswerQuestionUseCase:
    def __init__(
        self,
        *,
        retriever: ContextRetrieverProtocol,
        generator: GenerationProtocol,
        history_repository: ConversationHistoryProtocol,
        default_top_k: int = 10,
        default_min_score: float | None = None,
        max_history_turns: int = 6,
        generation_parameters: GenerationParameters | None = None,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._history_repository = history_repository
        self._default_top_k = default_top_k
        self._default_min_score = default_min_score
        self._max_history_turns = max_history_turns
        self._generation_parameters = generation_parameters

    async def answer(self, request: AnswerRequest) -> AnswerResponse:
        normalized_question = request.question.strip()
        if not normalized_question:
            raise InvalidQuestionError("Question must not be empty.")

        resolved_top_k = (
            request.top_k
            if request.top_k is not None
            else self._default_top_k
        )
        resolved_min_score = (
            request.min_score
            if request.min_score is not None
            else self._default_min_score
        )

        history: tuple[ChatTurn, ...] = ()
        if request.session_id is not None:
            history = await self._history_repository.get_recent_turns(
                request.session_id,
                limit=self._max_history_turns,
            )

        retrieval_result = await self._retriever.retrieve(
            RetrievalQuery(
                query_text=normalized_question,
                top_k=resolved_top_k,
                min_score=resolved_min_score,
                document_ids=request.document_ids,
            )
        )

        if retrieval_result.is_empty:
            logger.info(
                "No relevant context found for question (top_k=%s, min_score=%s, has_doc_filter=%s).",
                resolved_top_k,
                resolved_min_score,
                request.document_ids is not None,
            )
            await self._record_turn(
                session_id=request.session_id,
                question=normalized_question,
                answer=_NO_CONTEXT_ANSWER,
            )
            return AnswerResponse(
                answer=_NO_CONTEXT_ANSWER,
                sources=(),
                formatted_sources="",
                is_grounded=False,
                model_name=None,
            )

        messages = build_answering_messages(
            question=normalized_question,
            formatted_context=retrieval_result.formatted_context,
            history=history,
            system_prompt_override=request.system_prompt_override,
        )

        generation_result = await self._generator.generate(
            GenerationRequest(
                messages=messages,
                parameters=self._generation_parameters,
            )
        )

        raw_answer = generation_result.content.strip()
        if not raw_answer:
            logger.warning(
                "Generation model returned empty content (model=%s, finish_reason=%s).",
                generation_result.model,
                generation_result.finish_reason,
            )
            raise AnsweringError("Generation model returned an empty answer.")

        await self._record_turn(
            session_id=request.session_id,
            question=normalized_question,
            answer=raw_answer,
        )

        formatted_sources = format_sources_footer(retrieval_result.chunks)

        return AnswerResponse(
            answer=raw_answer,
            sources=retrieval_result.chunks,
            formatted_sources=formatted_sources,
            is_grounded=True,
            model_name=generation_result.model,
        )

    async def _record_turn(
        self,
        *,
        session_id: str | None,
        question: str,
        answer: str,
    ) -> None:
        if session_id is None:
            return
        await self._history_repository.append_turns(
            session_id,
            (
                ChatTurn(role=ChatRole.USER, content=question),
                ChatTurn(role=ChatRole.ASSISTANT, content=answer),
            ),
        )
