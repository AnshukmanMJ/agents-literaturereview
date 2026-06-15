from __future__ import annotations

import structlog

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from src.config import settings
from src.llm import chat

log = structlog.get_logger(__name__)


async def distill_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    if len(messages) <= settings.short_term_message_cap:
        return messages

    log.info("short_term.distilling", count=len(messages))

    conversation = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in messages[:-5]
    )

    try:
        summary = await chat(
            model=settings.retriever_model,
            messages=[
                {
                    "role": "user",
                    "content": f"Summarize this research conversation concisely:\n\n{conversation}",
                }
            ],
            max_tokens=512,
        )
    except Exception as exc:
        log.error("short_term.distill_error", error=str(exc))
        return messages[-settings.short_term_message_cap :]

    distilled: list[BaseMessage] = [
        AIMessage(content=f"[Conversation summary]: {summary}"),
        *messages[-5:],
    ]
    log.info("short_term.distilled", original=len(messages), distilled=len(distilled))
    return distilled
