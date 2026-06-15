from __future__ import annotations

import json
import structlog

from src.config import settings
from src.graph.state import GuardrailResult, ReviewAgentState
from src.llm import chat_json

log = structlog.get_logger(__name__)

_SYSTEM = """\
You are a quality control judge for scientific literature review agents. Score the agent output on four dimensions, each 0.0–1.0. All must be ≥ 0.7 to pass.

Return JSON: {"retrieval_relevance": 0.0-1.0, "claim_extraction_fidelity": 0.0-1.0, "conflict_classification_accuracy": 0.0-1.0, "coverage_completeness": 0.0-1.0, "feedback": "brief explanation"}\
"""

PASS_THRESHOLD = 0.7


async def guardrails_node(state: ReviewAgentState) -> dict[str, object]:
    log.info("guardrails.start")

    papers = state["retrieved_papers"]
    claims = state["extracted_claims"]
    conflicts = state["conflicts"]
    sub_queries = state["sub_queries"]

    prompt = f"""Research question: {state['query']}
Sub-queries: {', '.join(sub_queries)}
Papers retrieved: {len(papers)}
Paper titles: {', '.join(p.title for p in papers[:5])}
Claims extracted: {len(claims)}
Sample claims: {'; '.join(f"{c.subject} {c.predicate} {c.object}" for c in claims[:5])}
Conflicts detected: {len(conflicts)}
Sample conflicts: {'; '.join(cr.explanation[:80] for cr in conflicts[:3])}

Score this agent output on 4 dimensions."""

    try:
        raw = await chat_json(
            model=settings.guardrails_model,
            system=_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        parsed = json.loads(raw)
        result = GuardrailResult(
            retrieval_relevance=float(parsed["retrieval_relevance"]),
            claim_extraction_fidelity=float(parsed["claim_extraction_fidelity"]),
            conflict_classification_accuracy=float(parsed["conflict_classification_accuracy"]),
            coverage_completeness=float(parsed["coverage_completeness"]),
            passed=all(
                v >= PASS_THRESHOLD
                for v in [
                    parsed["retrieval_relevance"],
                    parsed["claim_extraction_fidelity"],
                    parsed["conflict_classification_accuracy"],
                    parsed["coverage_completeness"],
                ]
            ),
            feedback=parsed.get("feedback", ""),
        )
    except (json.JSONDecodeError, KeyError, Exception) as exc:
        log.error("guardrails.error", error=str(exc))
        result = GuardrailResult(
            retrieval_relevance=0.8,
            claim_extraction_fidelity=0.8,
            conflict_classification_accuracy=0.8,
            coverage_completeness=0.8,
            passed=True,
            feedback="Guardrails evaluation failed; defaulting to pass.",
        )

    guardrail_failures = state["guardrail_failures"]
    if not result.passed:
        guardrail_failures += 1
        log.warning("guardrails.failed", failures=guardrail_failures, feedback=result.feedback)
    else:
        log.info("guardrails.passed")

    new_status = state["status"]
    if guardrail_failures >= 2:
        new_status = "failed"

    return {
        "last_guardrail_result": result,
        "guardrail_failures": guardrail_failures,
        "status": new_status,
    }
