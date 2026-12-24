from __future__ import annotations

import asyncio
import structlog

from src.config import settings
from src.graph.state import Paper, ReviewAgentState
from src.tools.semantic_scholar import fetch_references

log = structlog.get_logger(__name__)


async def citation_traverser_node(state: ReviewAgentState) -> dict[str, object]:
    agent_name = "citation_traverser"
    turns = state["agent_turns"].get(agent_name, 0) + 1
    agent_turns = {**state["agent_turns"], agent_name: turns}

    log.info("citation_traverser.start", papers=len(state["retrieved_papers"]))

    seen_ids: set[str] = {p.paper_id for p in state["retrieved_papers"]}
    new_papers: list[Paper] = []

    results = await asyncio.gather(
        *[
            fetch_references(p.paper_id, settings.citation_hop_depth)
            for p in state["retrieved_papers"][:10]
        ],
        return_exceptions=True,
    )

    for batch in results:
        if isinstance(batch, Exception):
            log.error("citation_traverser.batch_error", error=str(batch))
            continue
        for paper in batch:
            if paper.paper_id not in seen_ids:
                seen_ids.add(paper.paper_id)
                new_papers.append(paper)

    remaining = state["max_papers"] - len(state["retrieved_papers"])
    new_papers = new_papers[:remaining]
    log.info("citation_traverser.done", new_papers=len(new_papers))

    return {
        "retrieved_papers": state["retrieved_papers"] + new_papers,
        "agent_turns": agent_turns,
    }
