from collections import defaultdict, deque
from collections.abc import Sequence

from app.answering.application.dto_models import ChatTurn

class InMemoryConversationHistoryRepository:
    def __init__(self, *, max_turns_per_session: int = 20) -> None:
        if max_turns_per_session < 1:
            raise ValueError("max_turns_per_session must be at least 1.")
        self._max_turns_per_session = max_turns_per_session
        self._sessions: defaultdict[str, deque[ChatTurn]] = defaultdict(
            lambda: deque(maxlen=self._max_turns_per_session)
        )

    async def get_recent_turns(
        self,
        session_id: str,
        *,
        limit: int,
    ) -> tuple[ChatTurn, ...]:
        if limit <= 0:
            return ()
        turns = self._sessions.get(session_id)
        if not turns:
            return ()
        return tuple(list(turns)[-limit:])

    async def append_turns(
        self,
        session_id: str,
        turns: Sequence[ChatTurn],
    ) -> None:
        if not turns:
            return
        self._sessions[session_id].extend(turns)
