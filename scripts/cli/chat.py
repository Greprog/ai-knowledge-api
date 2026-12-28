import asyncio
from uuid import uuid4

from app.answering.application.dto_models import AnswerRequest
from app.answering.application.ports.protocols import (
    QuestionAnsweringProtocol,
)

from scripts.cli.helpers import (
    append_transcript,
    create_transcript_file,
)


async def run_chat_mode(
    answering: QuestionAnsweringProtocol,
) -> None:
    session_id = str(uuid4())
    transcript = create_transcript_file(session_id)

    print(
        f"\n[Chat] Session: {session_id} | Log: {transcript}"
    )
    print("Commands: /new (reset session), /back (main menu)\n")

    while True:
        raw = await asyncio.to_thread(input, "You > ")
        question = raw.strip()

        if not question:
            continue

        if question == "/back":
            return

        if question == "/new":
            session_id = str(uuid4())
            transcript = create_transcript_file(session_id)

            print(
                f"\n[Chat] New session: {session_id} "
                f"| Log: {transcript}\n"
            )
            continue

        try:
            response = await answering.answer(
                AnswerRequest(
                    question=question,
                    session_id=session_id,
                )
            )

            print(f"\nAssistant:\n{response.answer}\n")

            if response.formatted_sources:
                print(
                    f"Sources:\n{response.formatted_sources}\n"
                )

            append_transcript(
                transcript,
                question,
                response.answer,
                response.formatted_sources,
            )

        except Exception as exc:
            print(f"\n[Error] {exc}\n")