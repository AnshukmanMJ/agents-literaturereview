from __future__ import annotations

import json
import structlog

from src.config import settings
from src.graph.state import ReviewAgentState
from src.llm import chat_json

log = structlog.get_logger(__name__)

_SYSTEM = """\
You are a research decomposition expert. Given a research question, produce 4–6 orthogonal sub-queries that together cover the question's scope.

Sub-queries must be:
- Specific and searchable on ArXiv/PubMed
- Non-overlapping in scope
- Ordered from foundational to applied

Return ONLY a JSON object: {"sub_queries": ["...", "...", ...]}\
"""


async def decomposer_node(state: ReviewAgentState) -> dict[str, object]:
    agent_name = "decomposer"
    turns = state["agent_turns"].get(agent_name, 0) + 1
    agent_turns = {**state["agent_turns"], agent_name: turns}

    log.info("decomposer.start", query=state["query"], turn=turns)

    try:
        raw = await chat_json(
            model=settings.decomposer_model,
            system=_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"Research question: {state['query']}\nDomain: {state['domain']}",
                }
            ],
            max_tokens=1024,
        )
        parsed = json.loads(raw)
        sub_queries: list[str] = parsed["sub_queries"]
        log.info("decomposer.done", sub_queries=sub_queries)
    except (json.JSONDecodeError, KeyError, Exception) as exc:
        log.error("decomposer.error", error=str(exc))
        sub_queries = [state["query"]]

    return {
        "sub_queries": sub_queries,
        "agent_turns": agent_turns,
    }
