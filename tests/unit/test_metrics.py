"""Unit tests for evaluation metrics."""
from __future__ import annotations

import pytest

from src.evaluation.metrics import (
    citation_coverage,
    conflict_recall,
    estimate_token_cost,
    retrieval_precision_at_k,
)
from src.graph.state import Paper, PaperClaim, ConflictReport


def _make_paper(paper_id: str) -> Paper:
    return Paper(
        paper_id=paper_id,
        title="T",
        abstract="A",
        authors=[],
        year=2024,
        source="arxiv",
        url="",
    )


def _make_claim(paper_id: str) -> PaperClaim:
    return PaperClaim(
        paper_id=paper_id,
        subject="X",
        predicate="does",
        object="Y",
        confidence=0.9,
        source_section="abstract",
        raw_quote="X does Y",
    )


def test_precision_at_k_perfect() -> None:
    papers = [_make_paper(f"p{i}") for i in range(5)]
    relevant = {f"p{i}" for i in range(5)}
    assert retrieval_precision_at_k(papers, relevant, k=5) == 1.0


def test_precision_at_k_none() -> None:
    papers = [_make_paper(f"p{i}") for i in range(5)]
    assert retrieval_precision_at_k(papers, {"z"}, k=5) == 0.0


def test_conflict_recall_empty_gt() -> None:
    assert conflict_recall([], []) == 1.0


def test_citation_coverage() -> None:
    papers = [_make_paper("p1"), _make_paper("p2")]
    review = "Paper p1 is cited here"
    score = citation_coverage(review, papers)
    assert 0.4 < score < 0.6


def test_token_cost_estimation() -> None:
    cost = estimate_token_cost(1_000_000, 500_000, "nvidia/llama-3.3-nemotron-super-49b-v1.5")
    assert cost > 0
