from __future__ import annotations

import asyncio
import structlog

from src.config import settings
from src.graph.state import Paper, ReviewAgentState
from src.tools.arxiv_api import fetch_arxiv_papers

log = structlog.get_logger(__name__)


async def arxiv_retriever_node(state: ReviewAgentState) -> dict[str, object]:
    agent_name = "arxiv_retriever"
    turns = state["agent_turns"].get(agent_name, 0) + 1
    agent_turns = {**state["agent_turns"], agent_name: turns}

    log.info("arxiv_retriever.start", sub_queries=len(state["sub_queries"]))

    results = await asyncio.gather(
        *[
            fetch_arxiv_papers(q, state["domain"], settings.max_papers_per_query)
            for q in state["sub_queries"]
        ],
        return_exceptions=True,
    )

    seen_ids: set[str] = {p.paper_id for p in state["retrieved_papers"]}
    new_papers: list[Paper] = []

    for batch in results:
        if isinstance(batch, Exception):
            log.error("arxiv_retriever.batch_error", error=str(batch))
            continue
        for paper in batch:
            if paper.paper_id not in seen_ids:
                seen_ids.add(paper.paper_id)
                new_papers.append(paper)

    new_papers = new_papers[: state["max_papers"]]
    log.info("arxiv_retriever.done", new_papers=len(new_papers))

    return {
        "retrieved_papers": state["retrieved_papers"] + new_papers,
        "agent_turns": agent_turns,
    }
