from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class ReviewRequest(BaseModel):
    query: str = Field(..., min_length=10, max_length=500)
    domain: str = Field(default="cs.CL")
    max_papers: int = Field(default=20, ge=1, le=100)
    retrieval_sources: List[str] = Field(default=["arxiv"])
    enable_citation_traversal: bool = Field(default=False)

    @model_validator(mode="after")
    def validate_sources(self) -> "ReviewRequest":
        valid = {"arxiv", "pubmed"}
        invalid = set(self.retrieval_sources) - valid
        if invalid:
            raise ValueError(f"Invalid sources: {invalid}. Must be subset of {valid}")
        return self


class ReviewJobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed", "max_turns_exceeded"]
    message: str = ""


class PaperOut(BaseModel):
    paper_id: str
    title: str
    authors: List[str]
    year: int
    source: str
    url: str
    citation_count: int
    has_code: bool


class ClaimOut(BaseModel):
    paper_id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    source_section: str


class ConflictOut(BaseModel):
    claim_a: ClaimOut
    claim_b: ClaimOut
    conflict_type: str
    severity: float
    credibility_weighted_score: float
    explanation: str


class CitationOut(BaseModel):
    paper_id: str
    title: str
    authors: List[str]
    year: int
    url: str
    citation_key: str


class GuardrailResultOut(BaseModel):
    retrieval_relevance: float
    claim_extraction_fidelity: float
    conflict_classification_accuracy: float
    coverage_completeness: float
    passed: bool
    feedback: str


class RunMetadataOut(BaseModel):
    run_id: str
    total_papers: int
    total_claims: int
    total_conflicts: int
    estimated_cost: float
    duration_seconds: Optional[float]


class ReviewResultResponse(BaseModel):
    job_id: str
    status: str
    query: str
    domain: str
    sub_queries: List[str]
    papers: List[PaperOut]
    claims: List[ClaimOut]
    conflicts: List[ConflictOut]
    consensus_scores: Dict[str, str]
    research_gaps: List[str]
    final_review: Optional[str]
    citations: List[CitationOut]
    guardrail_result: Optional[GuardrailResultOut]
    run_metadata: Optional[RunMetadataOut]
