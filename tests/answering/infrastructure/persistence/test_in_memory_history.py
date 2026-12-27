import pytest

from app.answering.application.dto_models import ChatRole, ChatTurn
from app.answering.infrastructure.persistence.in_memory_history import (
    InMemoryConversationHistoryRepository,
)


def test_init_raises_when_max_turns_less_than_one() -> None:
    with pytest.raises(ValueError, match="max_turns_per_session"):
        InMemoryConversationHistoryRepository(max_turns_per_session=0)


@pytest.mark.asyncio
async def test_append_and_get_recent_turns_isolates_sessions() -> None:
    repo = InMemoryConversationHistoryRepository(max_turns_per_session=10)
    turn_1 = ChatTurn(role=ChatRole.USER, content="Hello")
    turn_2 = ChatTurn(role=ChatRole.ASSISTANT, content="Hi there")
    other_turn = ChatTurn(role=ChatRole.USER, content="Other session")

    await repo.append_turns("session-a", (turn_1, turn_2))
    await repo.append_turns("session-b", (other_turn,))

    assert await repo.get_recent_turns("session-a", limit=10) == (turn_1, turn_2)
    assert await repo.get_recent_turns("session-b", limit=10) == (other_turn,)
    assert await repo.get_recent_turns("unknown-session", limit=10) == ()


@pytest.mark.asyncio
async def test_get_recent_turns_respects_limit_and_evicts_old_entries() -> None:
    repo = InMemoryConversationHistoryRepository(max_turns_per_session=3)
    turns = tuple(
        ChatTurn(role=ChatRole.USER, content=f"msg-{i}")
        for i in range(1, 5)
    )

    await repo.append_turns("session-1", turns)

    # Buffer capacity is 3, so "msg-1" was evicted
    assert await repo.get_recent_turns("session-1", limit=5) == turns[1:]
    # Limit=2 returns only the last 2 turns
    assert await repo.get_recent_turns("session-1", limit=2) == turns[2:]
    assert await repo.get_recent_turns("session-1", limit=0) == ()
