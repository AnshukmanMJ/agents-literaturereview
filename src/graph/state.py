from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


ConsensusLevel = Literal["strong", "contested", "emerging"]


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str
    authors: List[str]
    year: int
    source: Literal["arxiv", "pubmed", "semantic_scholar"]
    url: str
    citation_count: int = 0
    has_code: bool = False
    journal: str = ""


@dataclass
class PaperClaim:
    paper_id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    source_section: Literal["abstract", "results", "conclusion", "introduction", "methods"]
    raw_quote: str


@dataclass
class ConflictReport:
    claim_a: PaperClaim
    claim_b: PaperClaim
    conflict_type: Literal["methodology", "scope", "temporal", "dataset"]
    severity: float
    credibility_weighted_score: float
    explanation: str


@dataclass
class Citation:
    paper_id: str
    title: str
    authors: List[str]
    year: int
    url: str
    citation_key: str


@dataclass
class GuardrailResult:
    retrieval_relevance: float
    claim_extraction_fidelity: float
    conflict_classification_accuracy: float
    coverage_completeness: float
    passed: bool
    feedback: str


@dataclass
class RunMetadata:
    run_id: str
    query_hash: str
    start_time: float
    end_time: Optional[float] = None
    total_papers: int = 0
    total_claims: int = 0
    total_conflicts: int = 0
    estimated_cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class ReviewAgentState(TypedDict):
    # Inputs
    query: str
    domain: str
    max_papers: int
    retrieval_sources: List[str]
    enable_citation_traversal: bool

    # Plan
    sub_queries: List[str]
    supervisor_turns: int
    agent_turns: Dict[str, int]
    status: Literal["running", "completed", "failed", "max_turns_exceeded"]

    # Retrieval
    retrieved_papers: List[Paper]
    paper_embeddings: Dict[str, List[float]]

    # Extraction
    extracted_claims: List[PaperClaim]
    credibility_scores: Dict[str, float]

    # Conflict analysis
    conflicts: List[ConflictReport]
    consensus_scores: Dict[str, ConsensusLevel]
    research_gaps: List[str]

    # Guardrails
    guardrail_failures: int
    last_guardrail_result: Optional[GuardrailResult]

    # Output
    messages: List[BaseMessage]
    final_review: Optional[str]
    citations: List[Citation]
    run_metadata: RunMetadata


def initial_state(
    query: str,
    domain: str = "cs.CL",
    max_papers: int = 20,
    retrieval_sources: Optional[List[str]] = None,
    enable_citation_traversal: bool = False,
    run_id: str = "",
    query_hash: str = "",
) -> ReviewAgentState:
    import time

    return ReviewAgentState(
        query=query,
        domain=domain,
        max_papers=max_papers,
        retrieval_sources=retrieval_sources or ["arxiv", "pubmed"],
        enable_citation_traversal=enable_citation_traversal,
        sub_queries=[],
        supervisor_turns=0,
        agent_turns={},
        status="running",
        retrieved_papers=[],
        paper_embeddings={},
        extracted_claims=[],
        credibility_scores={},
        conflicts=[],
        consensus_scores={},
        research_gaps=[],
        guardrail_failures=0,
        last_guardrail_result=None,
        messages=[],
        final_review=None,
        citations=[],
        run_metadata=RunMetadata(
            run_id=run_id,
            query_hash=query_hash,
            start_time=time.time(),
        ),
    )
