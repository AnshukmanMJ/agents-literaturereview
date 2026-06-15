"""StateGraph assembly + CLI entry point."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import uuid

import structlog
from langgraph.graph import END, START, StateGraph

from src.graph.guardrails import guardrails_node
from src.graph.nodes.arxiv_retriever import arxiv_retriever_node
from src.graph.nodes.citation_traverser import citation_traverser_node
from src.graph.nodes.conflict_detector import conflict_detector_node
from src.graph.nodes.decomposer import decomposer_node
from src.graph.nodes.extractor import extractor_node
from src.graph.nodes.pubmed_retriever import pubmed_retriever_node
from src.graph.nodes.synthesizer import synthesizer_node
from src.graph.router import (
    route_after_arxiv,
    route_after_decomposer,
    route_after_guardrails,
    route_after_pubmed,
    route_after_supervisor,
)
from src.graph.state import ReviewAgentState, initial_state
from src.graph.supervisor import supervisor_node

log = structlog.get_logger(__name__)


def build_graph() -> StateGraph:
    g = StateGraph(ReviewAgentState)

    g.add_node("supervisor", supervisor_node)
    g.add_node("decomposer", decomposer_node)
    g.add_node("arxiv_retriever", arxiv_retriever_node)
    g.add_node("pubmed_retriever", pubmed_retriever_node)
    g.add_node("citation_traverser", citation_traverser_node)
    g.add_node("extractor", extractor_node)
    g.add_node("conflict_detector", conflict_detector_node)
    g.add_node("guardrails", guardrails_node)
    g.add_node("synthesizer", synthesizer_node)

    g.add_edge(START, "supervisor")

    g.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "end": END,
            "decomposer": "decomposer",
            "retrievers": "arxiv_retriever",
        },
    )

    g.add_conditional_edges(
        "decomposer",
        route_after_decomposer,
        {
            "arxiv_retriever": "arxiv_retriever",
            "pubmed_retriever": "pubmed_retriever",
            "extractor": "extractor",
        },
    )

    g.add_conditional_edges(
        "arxiv_retriever",
        route_after_arxiv,
        {
            "pubmed_retriever": "pubmed_retriever",
            "citation_traverser": "citation_traverser",
            "extractor": "extractor",
        },
    )

    g.add_conditional_edges(
        "pubmed_retriever",
        route_after_pubmed,
        {
            "citation_traverser": "citation_traverser",
            "extractor": "extractor",
        },
    )

    g.add_edge("citation_traverser", "extractor")
    g.add_edge("extractor", "conflict_detector")
    g.add_edge("conflict_detector", "guardrails")

    g.add_conditional_edges(
        "guardrails",
        route_after_guardrails,
        {
            "end": END,
            "supervisor": "supervisor",
            "synthesizer": "synthesizer",
        },
    )

    g.add_edge("synthesizer", END)

    return g


def compile_graph():
    return build_graph().compile()


async def run_review(
    query: str,
    domain: str = "cs.CL",
    max_papers: int = 20,
    retrieval_sources: list[str] | None = None,
    enable_citation_traversal: bool = False,
) -> ReviewAgentState:
    run_id = str(uuid.uuid4())
    query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]

    state = initial_state(
        query=query,
        domain=domain,
        max_papers=max_papers,
        retrieval_sources=retrieval_sources or ["arxiv"],
        enable_citation_traversal=enable_citation_traversal,
        run_id=run_id,
        query_hash=query_hash,
    )

    graph = compile_graph()
    log.info("graph.start", run_id=run_id, query=query[:80])
    final_state: ReviewAgentState = await graph.ainvoke(state)  # type: ignore[assignment]
    log.info("graph.done", status=final_state["status"])
    return final_state


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Literature Review Agent CLI")
    parser.add_argument("--query", required=True)
    parser.add_argument("--domain", default="cs.CL")
    parser.add_argument("--max_papers", type=int, default=20)
    parser.add_argument("--sources", nargs="+", default=["arxiv"])
    parser.add_argument("--citation_traversal", action="store_true")
    args = parser.parse_args()

    state = asyncio.run(
        run_review(
            query=args.query,
            domain=args.domain,
            max_papers=args.max_papers,
            retrieval_sources=args.sources,
            enable_citation_traversal=args.citation_traversal,
        )
    )

    print(f"\n{'='*60}")
    print(f"Status: {state['status']}")
    print(f"Papers: {len(state['retrieved_papers'])}")
    print(f"Claims: {len(state['extracted_claims'])}")
    print(f"Conflicts: {len(state['conflicts'])}")
    print(f"\n--- REVIEW ---\n{state.get('final_review', 'No review generated')}")
    print(f"\n--- RESEARCH GAPS ---")
    for gap in state.get("research_gaps", []):
        print(f"  • {gap}")


if __name__ == "__main__":
    _cli()
