from collections.abc import Sequence
from typing import Protocol

from app.answering.application.dto_models import ChatTurn

class ConversationHistoryProtocol(Protocol):
    async def get_recent_turns(
        self,
        session_id: str,
        *,
        limit: int,
    ) -> tuple[ChatTurn, ...]: ...

    async def append_turns(
        self,
        session_id: str,
        turns: Sequence[ChatTurn],
    ) -> None: ...
