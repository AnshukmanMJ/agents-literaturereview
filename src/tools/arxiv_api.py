from __future__ import annotations

import hashlib
import json
import structlog
import asyncio

import arxiv

from src.config import settings
from src.graph.state import Paper

log = structlog.get_logger(__name__)


def _cache_key(query: str, domain: str, max_results: int) -> str:
    raw = f"arxiv:{query}:{domain}:{max_results}"
    return hashlib.sha256(raw.encode()).hexdigest()


async def fetch_arxiv_papers(
    query: str,
    domain: str,
    max_results: int,
) -> list[Paper]:
    search_query = f"{query} AND cat:{domain}" if domain else query

    try:
        import redis.asyncio as aioredis
        redis_client = aioredis.from_url(settings.redis_url)
        cache_key = _cache_key(query, domain, max_results)
        cached = await redis_client.get(cache_key)
        if cached:
            log.debug("arxiv_api.cache_hit", key=cache_key)
            raw_list = json.loads(cached)
            await redis_client.aclose()
            return [Paper(**p) for p in raw_list]
    except Exception as exc:
        log.debug("arxiv_api.redis_unavailable", error=str(exc))
        redis_client = None
        cached = None

    def _sync_fetch() -> list[dict[str, object]]:
        client = arxiv.Client()
        search = arxiv.Search(
            query=search_query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        papers = []
        for result in client.results(search):
            papers.append({
                "paper_id": result.entry_id.split("/")[-1],
                "title": result.title,
                "abstract": result.summary,
                "authors": [a.name for a in result.authors[:5]],
                "year": result.published.year,
                "source": "arxiv",
                "url": result.entry_id,
                "citation_count": 0,
                "has_code": False,
                "journal": result.journal_ref or "",
            })
        return papers

    try:
        loop = asyncio.get_running_loop()
        raw_list = await loop.run_in_executor(None, _sync_fetch)
    except Exception as exc:
        log.error("arxiv_api.fetch_error", error=str(exc))
        return []

    papers = [Paper(**p) for p in raw_list]

    try:
        if redis_client:
            await redis_client.setex(
                cache_key,
                settings.tool_cache_ttl_seconds,
                json.dumps(raw_list),
            )
            await redis_client.aclose()
    except Exception as exc:
        log.debug("arxiv_api.cache_write_error", error=str(exc))

    log.info("arxiv_api.fetched", count=len(papers), query=query[:50])
    return papers


async def fetch_arxiv_by_ids(arxiv_ids: list[str]) -> list[Paper]:
    """Fetch specific ArXiv papers by ID using id_list — more reliable than query string."""
    def _sync_fetch() -> list[dict[str, object]]:
        client = arxiv.Client()
        search = arxiv.Search(id_list=arxiv_ids, max_results=len(arxiv_ids))
        papers = []
        for result in client.results(search):
            papers.append({
                "paper_id": result.entry_id.split("/")[-1],
                "title": result.title,
                "abstract": result.summary,
                "authors": [a.name for a in result.authors[:5]],
                "year": result.published.year,
                "source": "arxiv",
                "url": result.entry_id,
                "citation_count": 0,
                "has_code": False,
                "journal": result.journal_ref or "",
            })
        return papers

    try:
        loop = asyncio.get_running_loop()
        raw_list = await loop.run_in_executor(None, _sync_fetch)
    except Exception as exc:
        log.error("arxiv_api.fetch_by_ids_error", error=str(exc))
        return []

    papers = [Paper(**p) for p in raw_list]
    log.info("arxiv_api.fetched_by_ids", count=len(papers), ids=arxiv_ids)
    return papers
