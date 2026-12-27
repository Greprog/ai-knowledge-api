from app.answering.application.ports.protocols import QuestionAnsweringProtocol
from app.answering.application.ports.repositories import (
    ConversationHistoryProtocol,
)
from app.answering.application.use_cases.answer_question import (
    AnswerQuestionUseCase,
)
from app.answering.infrastructure.persistence.in_memory_history import (
    InMemoryConversationHistoryRepository,
)
from app.core.config import settings
from app.model_access.generation.protocols import GenerationProtocol
from app.retrieval.application.ports.protocols import ContextRetrieverProtocol

def build_answer_question_use_case(
    *,
    retriever: ContextRetrieverProtocol,
    generator: GenerationProtocol,
    history_repository: ConversationHistoryProtocol | None = None,
) -> QuestionAnsweringProtocol:
    resolved_history = (
        history_repository
        if history_repository is not None
        else InMemoryConversationHistoryRepository(
            max_turns_per_session=max(
                settings.answering.max_history_turns * 2,
                10,
            )
        )
    )

    return AnswerQuestionUseCase(
        retriever=retriever,
        generator=generator,
        history_repository=resolved_history,
        default_top_k=settings.answering.default_top_k,
        default_min_score=settings.answering.default_min_score,
        max_history_turns=settings.answering.max_history_turns,
    )
