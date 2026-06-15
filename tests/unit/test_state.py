"""Unit tests for state schema and initial_state factory."""
from __future__ import annotations

import pytest

from src.graph.state import Paper, PaperClaim, initial_state


def test_initial_state_defaults() -> None:
    state = initial_state(query="test query")
    assert state["query"] == "test query"
    assert state["domain"] == "cs.CL"
    assert state["status"] == "running"
    assert state["sub_queries"] == []
    assert state["retrieved_papers"] == []
    assert state["extracted_claims"] == []
    assert state["supervisor_turns"] == 0
    assert state["guardrail_failures"] == 0


def test_initial_state_custom_sources() -> None:
    state = initial_state(query="q", retrieval_sources=["arxiv", "pubmed"])
    assert "arxiv" in state["retrieval_sources"]
    assert "pubmed" in state["retrieval_sources"]


def test_paper_dataclass() -> None:
    p = Paper(
        paper_id="1234.5678",
        title="Test Paper",
        abstract="Abstract text",
        authors=["Author A"],
        year=2024,
        source="arxiv",
        url="https://arxiv.org/abs/1234.5678",
    )
    assert p.paper_id == "1234.5678"
    assert p.citation_count == 0
    assert p.has_code is False


def test_paper_claim_dataclass() -> None:
    claim = PaperClaim(
        paper_id="1234.5678",
        subject="BERT",
        predicate="outperforms",
        object="GPT-2 on GLUE",
        confidence=0.95,
        source_section="results",
        raw_quote="BERT achieves SOTA on GLUE...",
    )
    assert 0.0 <= claim.confidence <= 1.0
