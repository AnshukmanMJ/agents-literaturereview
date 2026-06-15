from __future__ import annotations

import structlog

from src.graph.state import ConflictReport, Paper, PaperClaim

log = structlog.get_logger(__name__)


def retrieval_precision_at_k(
    retrieved: list[Paper],
    relevant_ids: set[str],
    k: int = 10,
) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for p in top_k if p.paper_id in relevant_ids)
    return hits / len(top_k)


def conflict_recall(
    detected: list[ConflictReport],
    ground_truth: list[tuple[str, str]],
) -> float:
    if not ground_truth:
        return 1.0
    detected_pairs = {
        tuple(sorted([cr.claim_a.paper_id, cr.claim_b.paper_id]))
        for cr in detected
    }
    gt_pairs = {tuple(sorted(pair)) for pair in ground_truth}
    hits = len(detected_pairs & gt_pairs)
    return hits / len(gt_pairs)


def citation_coverage(
    final_review: str,
    papers: list[Paper],
) -> float:
    if not papers:
        return 0.0
    cited = sum(1 for p in papers if p.paper_id in final_review)
    return cited / len(papers)


def estimate_token_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    pricing = {
        "claude-opus-4-7": (0.015, 0.075),
        "claude-sonnet-4-6": (0.003, 0.015),
        "claude-haiku-4-5-20251001": (0.00025, 0.00125),
    }
    in_price, out_price = pricing.get(model, (0.003, 0.015))
    return (input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price
