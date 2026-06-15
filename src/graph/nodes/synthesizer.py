from __future__ import annotations

import json
import time
import structlog

from src.config import settings
from src.graph.state import Citation, ReviewAgentState
from src.llm import chat, chat_json

log = structlog.get_logger(__name__)

_SYSTEM = """\
You are a scientific literature review expert. Synthesize the provided papers, claims, and conflicts into a structured academic review.

Structure your review as:
## Overview
## Methodology Comparison
## Key Findings
## Conflicts & Contradictions
## Research Gaps
## Conclusion

Be precise. Cite papers by their ID in [brackets]. Surface real contradictions.\
"""


async def synthesizer_node(state: ReviewAgentState) -> dict[str, object]:
    agent_name = "synthesizer"
    turns = state["agent_turns"].get(agent_name, 0) + 1
    agent_turns = {**state["agent_turns"], agent_name: turns}

    log.info("synthesizer.start", papers=len(state["retrieved_papers"]))

    papers_summary = "\n".join(
        f"[{p.paper_id}] {p.title} ({p.year}) — {p.abstract[:300]}..."
        for p in state["retrieved_papers"][:20]
    )
    claims_summary = "\n".join(
        f"• {c.subject} {c.predicate} {c.object} (conf={c.confidence:.2f}, paper={c.paper_id})"
        for c in state["extracted_claims"][:30]
    )
    conflicts_summary = "\n".join(
        f"• CONFLICT [{cr.conflict_type}] severity={cr.severity:.2f}: {cr.explanation}"
        for cr in state["conflicts"][:15]
    )

    review_prompt = f"""Research Question: {state['query']}
Sub-queries: {', '.join(state['sub_queries'])}

Papers ({len(state['retrieved_papers'])}):
{papers_summary}

Claims:
{claims_summary}

Conflicts:
{conflicts_summary}

Write a comprehensive structured literature review."""

    try:
        final_review = await chat(
            model=settings.synthesis_model,
            system=_SYSTEM,
            messages=[{"role": "user", "content": review_prompt}],
            max_tokens=4096,
        )

        gaps_raw = await chat_json(
            model=settings.synthesis_model,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Based on this review of '{state['query']}' covering "
                        f"{len(state['retrieved_papers'])} papers and {len(state['conflicts'])} conflicts, "
                        f"list 3–5 specific research gaps as JSON: {{\"gaps\": [\"...\"]}}",
                    ),
                }
            ],
            max_tokens=512,
        )
        research_gaps: list[str] = json.loads(gaps_raw).get("gaps", [])

    except (Exception, json.JSONDecodeError) as exc:
        log.error("synthesizer.error", error=str(exc))
        final_review = f"Synthesis failed: {exc}"
        research_gaps = []

    citations: list[Citation] = [
        Citation(
            paper_id=p.paper_id,
            title=p.title,
            authors=p.authors,
            year=p.year,
            url=p.url,
            citation_key=f"[{p.paper_id}]",
        )
        for p in state["retrieved_papers"]
    ]

    metadata = state["run_metadata"]
    metadata.end_time = time.time()
    metadata.total_papers = len(state["retrieved_papers"])
    metadata.total_claims = len(state["extracted_claims"])
    metadata.total_conflicts = len(state["conflicts"])

    log.info("synthesizer.done")

    return {
        "final_review": final_review,
        "research_gaps": research_gaps,
        "citations": citations,
        "status": "completed",
        "run_metadata": metadata,
        "agent_turns": agent_turns,
    }
