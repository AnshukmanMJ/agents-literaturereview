from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

_ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$|^[a-zA-Z.-]+/\d{7}$")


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


# ── Session schemas ──────────────────────────────────────────────────────────

class CreateSessionRequest(BaseModel):
    title: str = Field(default="", max_length=200)


class SessionSummary(BaseModel):
    session_id: str
    title: str
    created_at: float
    paper_count: int
    message_count: int
    batch_count: int


class SessionBatch(BaseModel):
    batch_id: str
    uploaded_at: float
    paper_ids: List[str]


class SessionPaperOut(BaseModel):
    paper_id: str
    title: str
    authors: List[str]
    year: int
    source: str
    url: str
    abstract: str
    filename: Optional[str] = None
    batch_number: int = 0


class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: float


class SessionDetail(BaseModel):
    session_id: str
    title: str
    created_at: float
    batches: List[SessionBatch]
    papers: List[SessionPaperOut]
    chat_history: List[ChatMessage]


class UploadPapersRequest(BaseModel):
    arxiv_ids: List[str] = Field(default_factory=list)
    pubmed_ids: List[str] = Field(default_factory=list)

    @field_validator("arxiv_ids", mode="before")
    @classmethod
    def validate_arxiv_ids(cls, v: object) -> List[str]:
        if not isinstance(v, list):
            raise ValueError("arxiv_ids must be a list")
        result = []
        for raw in v:
            aid = str(raw).strip()
            if not aid:
                continue
            # Strip version suffix before validating to allow "2301.00001v2"
            if not _ARXIV_ID_RE.match(aid):
                raise ValueError(
                    f"Invalid ArXiv ID {aid!r}. "
                    "Expected format: '2301.00001', '2301.00001v2', or 'cs/0701013'."
                )
            result.append(aid)
        return result


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    session_id: str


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
