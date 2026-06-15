from __future__ import annotations

import asyncio
import json
import structlog
from itertools import combinations
from typing import Optional

from src.config import settings
from src.graph.state import (
    ConflictReport,
    ConsensusLevel,
    PaperClaim,
    ReviewAgentState,
)
from src.llm import chat_json

log = structlog.get_logger(__name__)

_SYSTEM = """\
You are a scientific conflict detection expert. Given two claims from different papers, determine if they conflict.

Return JSON: {"conflicts": true|false, "conflict_type": "methodology"|"scope"|"temporal"|"dataset"|null, "severity": 0.0-1.0, "explanation": "..."}\
"""


async def _compare_claims(
    claim_a: PaperClaim,
    claim_b: PaperClaim,
    credibility_scores: dict[str, float],
) -> Optional[ConflictReport]:
    prompt = f"""Claim A (paper {claim_a.paper_id}):
{claim_a.subject} {claim_a.predicate} {claim_a.object}
Quote: "{claim_a.raw_quote}"

Claim B (paper {claim_b.paper_id}):
{claim_b.subject} {claim_b.predicate} {claim_b.object}
Quote: "{claim_b.raw_quote}"

Do these claims conflict?"""

    try:
        raw = await chat_json(
            model=settings.conflict_model,
            system=_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        parsed = json.loads(raw)
        if not parsed.get("conflicts"):
            return None

        cred_a = credibility_scores.get(claim_a.paper_id, 0.5)
        cred_b = credibility_scores.get(claim_b.paper_id, 0.5)
        cred_weighted = parsed["severity"] * (cred_a + cred_b) / 2

        return ConflictReport(
            claim_a=claim_a,
            claim_b=claim_b,
            conflict_type=parsed["conflict_type"],
            severity=float(parsed["severity"]),
            credibility_weighted_score=cred_weighted,
            explanation=parsed["explanation"],
        )
    except (json.JSONDecodeError, KeyError, Exception) as exc:
        log.error("conflict_detector.compare_error", error=str(exc))
        return None


def _compute_consensus(
    claims: list[PaperClaim],
    conflicts: list[ConflictReport],
) -> dict[str, ConsensusLevel]:
    claim_keys = {f"{c.subject}|{c.predicate}|{c.object}" for c in claims}
    conflicted: set[str] = set()
    for cr in conflicts:
        conflicted.add(f"{cr.claim_a.subject}|{cr.claim_a.predicate}|{cr.claim_a.object}")
        conflicted.add(f"{cr.claim_b.subject}|{cr.claim_b.predicate}|{cr.claim_b.object}")

    paper_support: dict[str, set[str]] = {}
    for c in claims:
        key = f"{c.subject}|{c.predicate}|{c.object}"
        paper_support.setdefault(key, set()).add(c.paper_id)

    consensus: dict[str, ConsensusLevel] = {}
    for key in claim_keys:
        if key in conflicted:
            consensus[key] = "contested"
        elif len(paper_support.get(key, set())) >= 3:
            consensus[key] = "strong"
        else:
            consensus[key] = "emerging"
    return consensus


def _compute_credibility(papers: list) -> dict[str, float]:  # type: ignore[type-arg]
    scores: dict[str, float] = {}
    for paper in papers:
        score = min(1.0, paper.citation_count / 500.0) * 0.6
        recency = max(0.0, 1.0 - (2025 - paper.year) / 10.0) * 0.3
        code_bonus = 0.1 if paper.has_code else 0.0
        scores[paper.paper_id] = score + recency + code_bonus
    return scores


async def conflict_detector_node(state: ReviewAgentState) -> dict[str, object]:
    agent_name = "conflict_detector"
    turns = state["agent_turns"].get(agent_name, 0) + 1
    agent_turns = {**state["agent_turns"], agent_name: turns}

    claims = state["extracted_claims"]
    log.info("conflict_detector.start", claims=len(claims))

    credibility_scores = _compute_credibility(state["retrieved_papers"])

    # Only cross-paper pairs, capped at 20 to keep latency reasonable
    cross_pairs = [
        (a, b) for a, b in combinations(claims, 2)
        if a.paper_id != b.paper_id
    ][:20]

    # Parallel — all pairs fired concurrently
    results = await asyncio.gather(
        *[_compare_claims(a, b, credibility_scores) for a, b in cross_pairs],
        return_exceptions=True,
    )

    conflicts: list[ConflictReport] = []
    for r in results:
        if isinstance(r, Exception):
            log.error("conflict_detector.pair_error", error=str(r))
        elif r is not None:
            conflicts.append(r)

    consensus_scores = _compute_consensus(claims, conflicts)
    log.info("conflict_detector.done", conflicts=len(conflicts))

    return {
        "conflicts": conflicts,
        "consensus_scores": consensus_scores,
        "credibility_scores": credibility_scores,
        "agent_turns": agent_turns,
    }
