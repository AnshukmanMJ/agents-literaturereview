from __future__ import annotations

import asyncio
import uuid
from typing import Literal, Optional

import structlog
from fastapi import APIRouter, BackgroundTasks, HTTPException

from src.api.schemas import (
    CitationOut,
    ClaimOut,
    ConflictOut,
    GuardrailResultOut,
    PaperOut,
    ReviewJobResponse,
    ReviewRequest,
    ReviewResultResponse,
    RunMetadataOut,
)
from src.graph.graph_builder import run_review
from src.graph.state import ReviewAgentState

log = structlog.get_logger(__name__)
router = APIRouter()

_jobs: dict[str, dict[str, object]] = {}


def _state_to_response(job_id: str, state: ReviewAgentState) -> ReviewResultResponse:
    papers = [
        PaperOut(
            paper_id=p.paper_id,
            title=p.title,
            authors=p.authors,
            year=p.year,
            source=p.source,
            url=p.url,
            citation_count=p.citation_count,
            has_code=p.has_code,
        )
        for p in state["retrieved_papers"]
    ]

    claims = [
        ClaimOut(
            paper_id=c.paper_id,
            subject=c.subject,
            predicate=c.predicate,
            object=c.object,
            confidence=c.confidence,
            source_section=c.source_section,
        )
        for c in state["extracted_claims"]
    ]

    conflicts = [
        ConflictOut(
            claim_a=ClaimOut(
                paper_id=cr.claim_a.paper_id,
                subject=cr.claim_a.subject,
                predicate=cr.claim_a.predicate,
                object=cr.claim_a.object,
                confidence=cr.claim_a.confidence,
                source_section=cr.claim_a.source_section,
            ),
            claim_b=ClaimOut(
                paper_id=cr.claim_b.paper_id,
                subject=cr.claim_b.subject,
                predicate=cr.claim_b.predicate,
                object=cr.claim_b.object,
                confidence=cr.claim_b.confidence,
                source_section=cr.claim_b.source_section,
            ),
            conflict_type=cr.conflict_type,
            severity=cr.severity,
            credibility_weighted_score=cr.credibility_weighted_score,
            explanation=cr.explanation,
        )
        for cr in state["conflicts"]
    ]

    guardrail_result = None
    gr = state.get("last_guardrail_result")
    if gr:
        guardrail_result = GuardrailResultOut(
            retrieval_relevance=gr.retrieval_relevance,
            claim_extraction_fidelity=gr.claim_extraction_fidelity,
            conflict_classification_accuracy=gr.conflict_classification_accuracy,
            coverage_completeness=gr.coverage_completeness,
            passed=gr.passed,
            feedback=gr.feedback,
        )

    run_meta = None
    rm = state.get("run_metadata")
    if rm:
        duration = None
        if rm.end_time and rm.start_time:
            duration = rm.end_time - rm.start_time
        run_meta = RunMetadataOut(
            run_id=rm.run_id,
            total_papers=rm.total_papers,
            total_claims=rm.total_claims,
            total_conflicts=rm.total_conflicts,
            estimated_cost=rm.estimated_cost,
            duration_seconds=duration,
        )

    citations = [
        CitationOut(
            paper_id=c.paper_id,
            title=c.title,
            authors=c.authors,
            year=c.year,
            url=c.url,
            citation_key=c.citation_key,
        )
        for c in state.get("citations", [])
    ]

    return ReviewResultResponse(
        job_id=job_id,
        status=state["status"],
        query=state["query"],
        domain=state["domain"],
        sub_queries=state["sub_queries"],
        papers=papers,
        claims=claims,
        conflicts=conflicts,
        consensus_scores=state.get("consensus_scores", {}),  # type: ignore[arg-type]
        research_gaps=state.get("research_gaps", []),
        final_review=state.get("final_review"),
        citations=citations,
        guardrail_result=guardrail_result,
        run_metadata=run_meta,
    )


async def _run_job(job_id: str, req: ReviewRequest) -> None:
    _jobs[job_id]["status"] = "running"
    try:
        state = await run_review(
            query=req.query,
            domain=req.domain,
            max_papers=req.max_papers,
            retrieval_sources=req.retrieval_sources,
            enable_citation_traversal=req.enable_citation_traversal,
        )
        _jobs[job_id]["state"] = state
        _jobs[job_id]["status"] = state["status"]
    except Exception as exc:
        log.error("review_job.error", job_id=job_id, error=str(exc))
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(exc)


@router.post("/review/run", response_model=ReviewJobResponse, status_code=202)
async def submit_review(req: ReviewRequest, background_tasks: BackgroundTasks) -> ReviewJobResponse:
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "queued", "state": None}
    background_tasks.add_task(_run_job, job_id, req)
    return ReviewJobResponse(job_id=job_id, status="queued", message="Review job queued.")


@router.get("/review/{job_id}", response_model=ReviewResultResponse)
async def get_review(job_id: str) -> ReviewResultResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    state: Optional[ReviewAgentState] = job.get("state")  # type: ignore[assignment]
    if state is None:
        status = job.get("status", "queued")
        return ReviewResultResponse(
            job_id=job_id,
            status=str(status),
            query="",
            domain="",
            sub_queries=[],
            papers=[],
            claims=[],
            conflicts=[],
            consensus_scores={},
            research_gaps=[],
            final_review=None,
            citations=[],
            guardrail_result=None,
            run_metadata=None,
        )

    return _state_to_response(job_id, state)
