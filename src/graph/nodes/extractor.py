from __future__ import annotations

import asyncio
import json
import structlog

from src.config import settings
from src.graph.state import Paper, PaperClaim, ReviewAgentState
from src.llm import chat_json

log = structlog.get_logger(__name__)

_SYSTEM = """\
You are a scientific claim extraction expert. Extract 2–5 key factual claims from the paper abstract as structured JSON.

Return: {"claims": [{"subject": "...", "predicate": "...", "object": "...", "confidence": 0.0-1.0, "source_section": "abstract|results|conclusion|introduction|methods", "raw_quote": "..."}]}\
"""


async def _extract_paper_claims(paper: Paper) -> list[PaperClaim]:
    prompt = f"""Extract factual claims from this paper:

Title: {paper.title}
Authors: {', '.join(paper.authors[:3])}
Year: {paper.year}
Abstract: {paper.abstract}"""

    try:
        raw = await chat_json(
            model=settings.extractor_model,
            system=_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
        )
        parsed = json.loads(raw)
        raw_claims = parsed.get("claims", [])
        return [
            PaperClaim(
                paper_id=paper.paper_id,
                subject=c["subject"],
                predicate=c["predicate"],
                object=c["object"],
                confidence=float(c["confidence"]),
                source_section=c["source_section"],
                raw_quote=c["raw_quote"],
            )
            for c in raw_claims
        ]
    except (json.JSONDecodeError, KeyError, Exception) as exc:
        log.error("extractor.paper_error", paper_id=paper.paper_id, error=str(exc))
        return []


async def extractor_node(state: ReviewAgentState) -> dict[str, object]:
    agent_name = "extractor"
    turns = state["agent_turns"].get(agent_name, 0) + 1
    agent_turns = {**state["agent_turns"], agent_name: turns}

    log.info("extractor.start", papers=len(state["retrieved_papers"]))

    already_extracted: set[str] = {c.paper_id for c in state["extracted_claims"]}
    new_papers = [p for p in state["retrieved_papers"] if p.paper_id not in already_extracted]

    batch_size = 5
    new_claims: list[PaperClaim] = []
    for i in range(0, len(new_papers), batch_size):
        batch = new_papers[i : i + batch_size]
        results = await asyncio.gather(
            *[_extract_paper_claims(p) for p in batch],
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, Exception):
                log.error("extractor.batch_error", error=str(result))
            else:
                new_claims.extend(result)

    log.info("extractor.done", new_claims=len(new_claims))

    return {
        "extracted_claims": state["extracted_claims"] + new_claims,
        "agent_turns": agent_turns,
    }
