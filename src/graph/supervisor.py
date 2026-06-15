from __future__ import annotations

import structlog

from src.config import settings
from src.graph.state import ReviewAgentState

log = structlog.get_logger(__name__)


async def supervisor_node(state: ReviewAgentState) -> dict[str, object]:
    turns = state["supervisor_turns"] + 1
    log.info("supervisor.tick", turns=turns)

    new_status = state["status"]
    if turns >= settings.max_supervisor_turns:
        new_status = "max_turns_exceeded"
        log.warning("supervisor.max_turns_exceeded", turns=turns)

    return {
        "supervisor_turns": turns,
        "status": new_status,
    }
