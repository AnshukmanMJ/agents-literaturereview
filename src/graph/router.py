from __future__ import annotations

from src.graph.state import ReviewAgentState


def route_after_supervisor(state: ReviewAgentState) -> str:
    if state["status"] in ("failed", "max_turns_exceeded"):
        return "end"
    if not state["sub_queries"]:
        return "decomposer"
    return "retrievers"


def route_after_guardrails(state: ReviewAgentState) -> str:
    if state["status"] in ("failed", "max_turns_exceeded"):
        return "end"
    result = state["last_guardrail_result"]
    if result is None or not result.passed:
        return "supervisor"
    return "synthesizer"


def route_after_decomposer(state: ReviewAgentState) -> str:
    sources = state["retrieval_sources"]
    if "arxiv" in sources:
        return "arxiv_retriever"
    if "pubmed" in sources:
        return "pubmed_retriever"
    return "extractor"


def route_after_arxiv(state: ReviewAgentState) -> str:
    if "pubmed" in state["retrieval_sources"]:
        return "pubmed_retriever"
    if state["enable_citation_traversal"]:
        return "citation_traverser"
    return "extractor"


def route_after_pubmed(state: ReviewAgentState) -> str:
    if state["enable_citation_traversal"]:
        return "citation_traverser"
    return "extractor"
