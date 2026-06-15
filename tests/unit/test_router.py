"""Unit tests for conditional edge routing logic."""
from __future__ import annotations

import pytest

from src.graph.router import (
    route_after_arxiv,
    route_after_decomposer,
    route_after_guardrails,
    route_after_pubmed,
    route_after_supervisor,
)
from src.graph.state import GuardrailResult, initial_state


def _state(**overrides: object):  # type: ignore[return]
    s = initial_state(query="test")
    s.update(overrides)  # type: ignore[arg-type]
    return s


def test_supervisor_routes_to_decomposer_when_no_sub_queries() -> None:
    state = _state(sub_queries=[], status="running")
    assert route_after_supervisor(state) == "decomposer"


def test_supervisor_routes_to_end_on_failed() -> None:
    state = _state(status="failed", sub_queries=[])
    assert route_after_supervisor(state) == "end"


def test_supervisor_routes_to_retrievers_when_sub_queries_exist() -> None:
    state = _state(sub_queries=["q1"], status="running")
    assert route_after_supervisor(state) == "retrievers"


def test_decomposer_routes_to_arxiv() -> None:
    state = _state(retrieval_sources=["arxiv"])
    assert route_after_decomposer(state) == "arxiv_retriever"


def test_decomposer_routes_to_pubmed_only() -> None:
    state = _state(retrieval_sources=["pubmed"])
    assert route_after_decomposer(state) == "pubmed_retriever"


def test_arxiv_routes_to_pubmed_when_in_sources() -> None:
    state = _state(retrieval_sources=["arxiv", "pubmed"], enable_citation_traversal=False)
    assert route_after_arxiv(state) == "pubmed_retriever"


def test_arxiv_routes_to_extractor_when_only_source() -> None:
    state = _state(retrieval_sources=["arxiv"], enable_citation_traversal=False)
    assert route_after_arxiv(state) == "extractor"


def test_guardrails_routes_to_synthesizer_on_pass() -> None:
    gr = GuardrailResult(
        retrieval_relevance=0.9,
        claim_extraction_fidelity=0.9,
        conflict_classification_accuracy=0.9,
        coverage_completeness=0.9,
        passed=True,
        feedback="",
    )
    state = _state(last_guardrail_result=gr, status="running")
    assert route_after_guardrails(state) == "synthesizer"


def test_guardrails_routes_to_supervisor_on_fail() -> None:
    gr = GuardrailResult(
        retrieval_relevance=0.5,
        claim_extraction_fidelity=0.5,
        conflict_classification_accuracy=0.5,
        coverage_completeness=0.5,
        passed=False,
        feedback="insufficient coverage",
    )
    state = _state(last_guardrail_result=gr, status="running")
    assert route_after_guardrails(state) == "supervisor"
