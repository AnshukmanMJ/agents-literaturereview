"""LLM-as-judge evaluation scorer."""
from __future__ import annotations

import argparse
import asyncio
import json
import structlog

from src.config import settings
from src.llm import chat_json

log = structlog.get_logger(__name__)

_SYSTEM = """\
You are an expert scientific literature review evaluator. Score this review on five dimensions (0.0–1.0):
1. accuracy — factual correctness
2. coverage — breadth of the literature addressed
3. conflict_fidelity — conflicts correctly identified
4. citation_quality — citations properly attributed
5. clarity — writing clarity and structure

Return JSON: {"accuracy": 0.0, "coverage": 0.0, "conflict_fidelity": 0.0, "citation_quality": 0.0, "clarity": 0.0, "overall": 0.0, "feedback": "..."}\
"""


async def score_review(
    query: str,
    review_text: str,
    expected_conflicts: list[str] | None = None,
) -> dict[str, object]:
    prompt = f"""Research Question: {query}

Review to evaluate:
{review_text[:3000]}

{"Expected conflicts to check: " + str(expected_conflicts) if expected_conflicts else ""}

Score this literature review."""

    try:
        raw = await chat_json(
            model=settings.guardrails_model,
            system=_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return json.loads(raw)  # type: ignore[return-value]
    except (json.JSONDecodeError, Exception) as exc:
        log.error("judge.score_error", error=str(exc))
        return {"error": str(exc)}


async def run_suite(suite_path: str) -> None:
    with open(suite_path) as f:
        cases = json.load(f)

    results = []
    for case in cases:
        log.info("judge.evaluating", query=case["query"][:60])
        score = await score_review(
            query=case["query"],
            review_text=case.get("review", ""),
            expected_conflicts=case.get("expected_conflicts"),
        )
        results.append({"case": case["query"][:60], "score": score})
        print(json.dumps(results[-1], indent=2))

    avg_overall = sum(
        float(r["score"].get("overall", 0.0))
        for r in results
        if isinstance(r["score"].get("overall"), (int, float))
    ) / max(len(results), 1)
    print(f"\nAverage overall: {avg_overall:.3f}")


def _cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()
    asyncio.run(run_suite(args.suite))


if __name__ == "__main__":
    _cli()
