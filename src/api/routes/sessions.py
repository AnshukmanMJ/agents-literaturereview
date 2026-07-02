"""Session API: upload papers, persist across visits, chat with the collection."""
from __future__ import annotations

from typing import List, Optional

import structlog
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    CreateSessionRequest,
    SessionDetail,
    SessionSummary,
    UploadPapersRequest,
    SessionBatch,
    SessionPaperOut,
    ChatMessage,
)
from src.session import chat as session_chat
from src.session import store
from src.tools.arxiv_api import fetch_arxiv_by_ids, fetch_arxiv_papers
from src.tools.pdf_extractor import pdf_to_paper_dict

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/session", tags=["sessions"])

_MAX_ARXIV_IDS = 20
_MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB
_MAX_PAPERS_PER_SESSION = 200

_ALLOWED_DOMAINS = {
    "cs.AI", "cs.CL", "cs.CV", "cs.LG", "cs.NE", "cs.RO",
    "stat.ML", "eess.IV", "math.OC", "q-bio", "physics",
}


def _build_session_detail(data: dict) -> SessionDetail:
    papers_dict = data.get("papers", {})
    batches_raw = data.get("batches", [])

    # Build paper_id → batch_number map
    paper_batch_num: dict[str, int] = {}
    for i, b in enumerate(batches_raw, 1):
        for pid in b.get("paper_ids", []):
            paper_batch_num[pid] = i

    papers = [
        SessionPaperOut(
            paper_id=p["paper_id"],
            title=p.get("title", ""),
            authors=p.get("authors", []),
            year=p.get("year", 0),
            source=p.get("source", "upload"),
            url=p.get("url", ""),
            abstract=p.get("abstract", ""),
            filename=p.get("filename"),
            batch_number=paper_batch_num.get(p["paper_id"], 0),
        )
        for p in papers_dict.values()
    ]

    batches = [
        SessionBatch(
            batch_id=b["batch_id"],
            uploaded_at=b["uploaded_at"],
            paper_ids=b["paper_ids"],
        )
        for b in batches_raw
    ]

    history = [
        ChatMessage(role=m["role"], content=m["content"], timestamp=m["timestamp"])
        for m in data.get("chat_history", [])
    ]

    return SessionDetail(
        session_id=data["session_id"],
        title=data.get("title", ""),
        created_at=data.get("created_at", 0),
        batches=batches,
        papers=papers,
        chat_history=history,
    )


def _get_session_or_404(session_id: str) -> dict:
    try:
        data = store.get_session(session_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")
    if data is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return data


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("", response_model=SessionDetail, status_code=201)
async def create_session(req: CreateSessionRequest) -> SessionDetail:
    session_id = store.create_session(title=req.title)
    data = store.get_session(session_id)
    return _build_session_detail(data)  # type: ignore[arg-type]


@router.get("", response_model=List[SessionSummary])
async def list_sessions() -> List[SessionSummary]:
    sessions = store.list_sessions()
    return [SessionSummary(**s) for s in sessions]


@router.get("/{session_id}", response_model=SessionDetail)
async def get_session(session_id: str) -> SessionDetail:
    data = _get_session_or_404(session_id)
    return _build_session_detail(data)


@router.delete("/{session_id}", status_code=204)
async def delete_session(session_id: str) -> None:
    try:
        ok = store.delete_session(session_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found")


@router.post("/{session_id}/upload/arxiv", response_model=SessionDetail)
async def upload_arxiv_papers(session_id: str, req: UploadPapersRequest) -> SessionDetail:
    """Fetch papers from ArXiv by ID and add to session."""
    data = _get_session_or_404(session_id)

    if not req.arxiv_ids:
        raise HTTPException(status_code=422, detail="arxiv_ids must be non-empty")
    if len(req.arxiv_ids) > _MAX_ARXIV_IDS:
        raise HTTPException(status_code=422, detail=f"Too many IDs — max {_MAX_ARXIV_IDS} per request")

    current_count = len(data.get("papers", {}))
    if current_count + len(req.arxiv_ids) > _MAX_PAPERS_PER_SESSION:
        raise HTTPException(
            status_code=422,
            detail=f"Session paper limit ({_MAX_PAPERS_PER_SESSION}) would be exceeded",
        )

    try:
        fetched = await fetch_arxiv_by_ids(req.arxiv_ids)
    except Exception as exc:
        log.error("session.arxiv_fetch_error", error=str(exc))
        fetched = []

    if not fetched:
        raise HTTPException(status_code=404, detail="No papers found for the provided ArXiv IDs")

    papers_to_add = [
        {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "abstract": paper.abstract,
            "full_text": paper.abstract,
            "authors": paper.authors,
            "year": paper.year,
            "source": paper.source,
            "url": paper.url,
            "citation_count": paper.citation_count,
            "has_code": paper.has_code,
            "journal": paper.journal,
        }
        for paper in fetched
    ]

    store.add_papers_to_session(session_id, papers_to_add)
    updated = store.get_session(session_id)
    return _build_session_detail(updated)  # type: ignore[arg-type]


@router.post("/{session_id}/upload/pdf", response_model=SessionDetail)
async def upload_pdf_papers(
    session_id: str,
    files: List[UploadFile] = File(...),
) -> SessionDetail:
    """Upload PDF files and add to session."""
    data = _get_session_or_404(session_id)

    current_count = len(data.get("papers", {}))
    papers_to_add = []
    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            continue
        content = await f.read()
        if len(content) > _MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail=f"{f.filename!r} exceeds 50 MB limit")
        if not content.startswith(b"%PDF"):
            raise HTTPException(status_code=422, detail=f"{f.filename!r} is not a valid PDF")
        paper = pdf_to_paper_dict(content, f.filename)
        papers_to_add.append(paper)
        log.info("session.pdf_uploaded", filename=f.filename, paper_id=paper["paper_id"])

    if not papers_to_add:
        raise HTTPException(status_code=422, detail="No valid PDF files provided")

    if current_count + len(papers_to_add) > _MAX_PAPERS_PER_SESSION:
        raise HTTPException(
            status_code=422,
            detail=f"Session paper limit ({_MAX_PAPERS_PER_SESSION}) would be exceeded",
        )

    store.add_papers_to_session(session_id, papers_to_add)
    updated = store.get_session(session_id)
    return _build_session_detail(updated)  # type: ignore[arg-type]


@router.post("/{session_id}/upload/query", response_model=SessionDetail)
async def upload_by_query(
    session_id: str,
    query: str = Form(..., max_length=500),
    domain: str = Form(default="cs.AI"),
    max_papers: int = Form(default=5, ge=1, le=50),
) -> SessionDetail:
    """Search ArXiv by keyword query and add results to session."""
    data = _get_session_or_404(session_id)
    if domain not in _ALLOWED_DOMAINS:
        raise HTTPException(status_code=422, detail=f"Unknown domain. Choose from: {sorted(_ALLOWED_DOMAINS)}")

    current_count = len(data.get("papers", {}))
    if current_count + max_papers > _MAX_PAPERS_PER_SESSION:
        raise HTTPException(
            status_code=422,
            detail=f"Session paper limit ({_MAX_PAPERS_PER_SESSION}) would be exceeded",
        )

    papers_batch = await fetch_arxiv_papers(query, domain, max_papers)
    papers_to_add = [
        {
            "paper_id": p.paper_id,
            "title": p.title,
            "abstract": p.abstract,
            "full_text": p.abstract,
            "authors": p.authors,
            "year": p.year,
            "source": p.source,
            "url": p.url,
            "citation_count": p.citation_count,
            "has_code": p.has_code,
            "journal": p.journal,
        }
        for p in papers_batch
    ]

    if papers_to_add:
        store.add_papers_to_session(session_id, papers_to_add)

    updated = store.get_session(session_id)
    return _build_session_detail(updated)  # type: ignore[arg-type]


@router.post("/{session_id}/chat", response_model=ChatResponse)
async def chat_with_session(session_id: str, req: ChatRequest) -> ChatResponse:
    """Ask a question about all papers in this session."""
    _get_session_or_404(session_id)

    try:
        answer = await session_chat.answer_question(session_id, req.question)
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")
    except Exception as exc:
        log.error("session.chat_llm_error", session_id=session_id, error=str(exc))
        raise HTTPException(status_code=503, detail="LLM service unavailable — please try again")

    return ChatResponse(answer=answer, session_id=session_id)
