from uuid import uuid4

from app.answering.application.dto_models import ChatRole, ChatTurn
from app.answering.application.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    build_answering_messages,
    format_sources_footer,
)
from app.model_access.generation.models import GenerationRole
from app.retrieval.application.dto_models import RetrievedChunkDTO


def _make_chunk(
    *,
    filename: str = "guide.pdf",
    page_numbers: tuple[int, ...] = (),
) -> RetrievedChunkDTO:
    return RetrievedChunkDTO(
        chunk_id=uuid4(),
        document_id=uuid4(),
        attempt_id=uuid4(),
        document_version=1,
        chunk_index=0,
        filename=filename,
        content="Sample chunk text.",
        score=0.9,
        section_path="Section 1",
        page_numbers=page_numbers,
        token_count=10,
    )


def test_build_answering_messages_assembles_system_history_and_context() -> None:
    history = (
        ChatTurn(role=ChatRole.USER, content="First question"),
        ChatTurn(role=ChatRole.ASSISTANT, content="First answer"),
    )

    messages = build_answering_messages(
        question="Second question",
        formatted_context="[Source 1] | file=guide.pdf\nChunk body",
        history=history,
    )

    assert len(messages) == 4
    assert messages[0].role is GenerationRole.SYSTEM
    assert messages[0].content == DEFAULT_SYSTEM_PROMPT

    assert messages[1].role is GenerationRole.USER
    assert messages[1].content == "First question"

    assert messages[2].role is GenerationRole.ASSISTANT
    assert messages[2].content == "First answer"

    assert messages[3].role is GenerationRole.USER
    assert "Context:\n[Source 1] | file=guide.pdf\nChunk body" in messages[3].content
    assert "Question:\nSecond question" in messages[3].content


def test_build_answering_messages_uses_system_prompt_override() -> None:
    custom_prompt = "You are a strict security auditor."

    messages = build_answering_messages(
        question="Check compliance",
        formatted_context="[Source 1] | file=policy.pdf\nRule 1",
        system_prompt_override=custom_prompt,
    )

    assert len(messages) == 2
    assert messages[0].role is GenerationRole.SYSTEM
    assert messages[0].content == custom_prompt


def test_format_sources_footer_formats_with_and_without_pages() -> None:
    sources = (
        _make_chunk(filename="architecture.pdf", page_numbers=(2, 5)),
        _make_chunk(filename="readme.md", page_numbers=()),
    )

    footer = format_sources_footer(sources)

    assert footer == (
        "* [Source 1] architecture.pdf (pages 2, 5)\n"
        "* [Source 2] readme.md"
    )


def test_format_sources_footer_returns_empty_string_when_no_sources() -> None:
    assert format_sources_footer(()) == ""
