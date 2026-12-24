from __future__ import annotations

import structlog
import httpx

from src.graph.state import Paper

log = structlog.get_logger(__name__)

_BASE = "https://api.semanticscholar.org/graph/v1"


async def fetch_references(paper_id: str, hop_depth: int = 1) -> list[Paper]:
    # Map source-prefixed IDs to Semantic Scholar's expected format.
    if paper_id.startswith("pmid:"):
        clean_id = "PMID:" + paper_id[5:]
    elif paper_id.startswith("arxiv:"):
        clean_id = "arXiv:" + paper_id[6:]
    elif paper_id.startswith("ss:"):
        clean_id = paper_id[3:]
    else:
        clean_id = paper_id
    # /references returns the paper's own reference list; each item has "citedPaper".
    # /citations (the former endpoint) returns papers that cite this paper and uses "citingPaper".
    url = f"{_BASE}/paper/{clean_id}/references"

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                url,
                params={"fields": "title,abstract,authors,year,externalIds,citationCount", "limit": 10},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        log.debug("semantic_scholar.fetch_error", paper_id=paper_id, error=str(exc))
        return []

    papers: list[Paper] = []
    for item in data.get("data", []):
        cited = item.get("citedPaper", {})
        if not cited.get("title"):
            continue
        ext_ids = cited.get("externalIds", {})
        paper_id_out = ext_ids.get("ArXiv") or ext_ids.get("PubMed") or cited.get("paperId", "")
        papers.append(
            Paper(
                paper_id=f"ss:{paper_id_out}",
                title=cited.get("title", ""),
                abstract=cited.get("abstract") or "",
                authors=[a["name"] for a in cited.get("authors", [])[:5]],
                year=cited.get("year") or 2000,
                source="semantic_scholar",
                url=f"https://www.semanticscholar.org/paper/{cited.get('paperId', '')}",
                citation_count=cited.get("citationCount", 0),
            )
        )

    return papers
