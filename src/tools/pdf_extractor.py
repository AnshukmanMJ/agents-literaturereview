"""Extract text from PDF bytes using pypdf."""
from __future__ import annotations

import io
import uuid
from typing import Optional

import structlog

log = structlog.get_logger(__name__)


def extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        return "\n\n".join(pages)
    except Exception as exc:
        log.error("pdf_extractor.error", error=str(exc))
        return ""


def pdf_to_paper_dict(
    pdf_bytes: bytes,
    filename: str,
    paper_id: Optional[str] = None,
) -> dict:
    text = extract_pdf_text(pdf_bytes)

    # Heuristic: first line of text is likely the title
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    title = lines[0][:200] if lines else filename.replace(".pdf", "")

    # Abstract: find "abstract" section or first 800 chars
    abstract = ""
    text_lower = text.lower()
    abs_idx = text_lower.find("abstract")
    if abs_idx != -1:
        intro_idx = text_lower.find("introduction", abs_idx)
        if intro_idx != -1 and intro_idx - abs_idx < 2000:
            abstract = text[abs_idx + 8 : intro_idx].strip()[:1000]
        else:
            abstract = text[abs_idx + 8 : abs_idx + 1008].strip()
    if not abstract:
        abstract = text[:800].strip()

    pid = paper_id or f"pdf_{str(uuid.uuid4())[:8]}"

    return {
        "paper_id": pid,
        "title": title,
        "abstract": abstract,
        "full_text": text[:8000],  # store first 8k chars for Q&A context
        "authors": [],
        "year": 0,
        "source": "upload",
        "url": "",
        "citation_count": 0,
        "has_code": False,
        "journal": "",
        "filename": filename,
    }
