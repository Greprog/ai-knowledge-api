from collections.abc import Sequence

from app.answering.application.dto_models import ChatRole, ChatTurn
from app.model_access.generation.models import (
    GenerationMessage,
    GenerationRole,
)
from app.retrieval.application.dto_models import RetrievedChunkDTO

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise knowledge base assistant. "
    "Answer the user's question strictly using the provided context sources. "
    "Cite supporting sources inline using their exact bracketed labels, such as [Source 1] or [Source 2]. "
    "Do not invent facts, filenames, or details not present in the context. "
    "If the provided context does not contain enough information to answer the question, "
    "explicitly state that the knowledge base does not contain sufficient information."
)

def build_answering_messages(
    *,
    question: str,
    formatted_context: str,
    history: Sequence[ChatTurn] = (),
    system_prompt_override: str | None = None,
) -> list[GenerationMessage]:
    system_prompt = system_prompt_override or DEFAULT_SYSTEM_PROMPT
    messages: list[GenerationMessage] = [
        GenerationMessage(
            role=GenerationRole.SYSTEM,
            content=system_prompt,
        )
    ]

    for turn in history:
        role = (
            GenerationRole.USER
            if turn.role is ChatRole.USER
            else GenerationRole.ASSISTANT
        )
        messages.append(
            GenerationMessage(
                role=role,
                content=turn.content,
            )
        )

    user_prompt = (
        f"Context:\n{formatted_context}\n\n"
        f"Question:\n{question}"
    )
    messages.append(
        GenerationMessage(
            role=GenerationRole.USER,
            content=user_prompt,
        )
    )
    return messages

def format_sources_footer(sources: Sequence[RetrievedChunkDTO]) -> str:
    if not sources:
        return ""

    lines: list[str] = []
    for index, chunk in enumerate(sources, start=1):
        if chunk.page_numbers:
            pages = ", ".join(str(page) for page in chunk.page_numbers)
            lines.append(f"* [Source {index}] {chunk.filename} (pages {pages})")
        else:
            lines.append(f"* [Source {index}] {chunk.filename}")

    return "\n".join(lines)
