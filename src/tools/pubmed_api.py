from __future__ import annotations

import asyncio
import hashlib
import json
import structlog
import xml.etree.ElementTree as ET

import httpx

from src.config import settings
from src.graph.state import Paper

log = structlog.get_logger(__name__)

_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _cache_key(query: str, max_results: int) -> str:
    raw = f"pubmed:{query}:{max_results}"
    return hashlib.sha256(raw.encode()).hexdigest()


async def fetch_pubmed_papers(query: str, max_results: int) -> list[Paper]:
    try:
        import redis.asyncio as aioredis
        redis_client = aioredis.from_url(settings.redis_url)
        cache_key = _cache_key(query, max_results)
        cached = await redis_client.get(cache_key)
        if cached:
            log.debug("pubmed_api.cache_hit", key=cache_key)
            raw_list = json.loads(cached)
            await redis_client.aclose()
            return [Paper(**p) for p in raw_list]
    except Exception as exc:
        log.debug("pubmed_api.redis_unavailable", error=str(exc))
        redis_client = None
        cached = None

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            search_resp = await client.get(
                _ESEARCH_URL,
                params={
                    "db": "pubmed",
                    "term": query,
                    "retmax": max_results,
                    "retmode": "json",
                    "sort": "relevance",
                },
            )
            search_resp.raise_for_status()
            ids: list[str] = search_resp.json()["esearchresult"]["idlist"]
        except (httpx.HTTPError, KeyError) as exc:
            log.error("pubmed_api.search_error", error=str(exc))
            return []

        if not ids:
            return []

        try:
            fetch_resp = await client.get(
                _EFETCH_URL,
                params={
                    "db": "pubmed",
                    "id": ",".join(ids),
                    "retmode": "xml",
                    "rettype": "abstract",
                },
            )
            fetch_resp.raise_for_status()
            root = ET.fromstring(fetch_resp.text)
        except (httpx.HTTPError, ET.ParseError) as exc:
            log.error("pubmed_api.fetch_error", error=str(exc))
            return []

    papers: list[Paper] = []
    for article in root.findall(".//PubmedArticle"):
        try:
            pmid_el = article.find(".//PMID")
            pmid = pmid_el.text if pmid_el is not None else "unknown"

            title_el = article.find(".//ArticleTitle")
            title = title_el.text or "" if title_el is not None else ""

            abstract_el = article.find(".//AbstractText")
            abstract = abstract_el.text or "" if abstract_el is not None else ""

            authors = [
                f"{a.findtext('LastName', '')} {a.findtext('ForeName', '')}".strip()
                for a in article.findall(".//Author")[:5]
            ]

            year_el = article.find(".//PubDate/Year")
            year = int(year_el.text) if year_el is not None and year_el.text else 2000

            journal_el = article.find(".//Journal/Title")
            journal = journal_el.text or "" if journal_el is not None else ""

            papers.append(
                Paper(
                    paper_id=f"pmid:{pmid}",
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    year=year,
                    source="pubmed",
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    citation_count=0,
                    has_code=False,
                    journal=journal,
                )
            )
        except (ValueError, AttributeError) as exc:
            log.debug("pubmed_api.parse_error", error=str(exc))
            continue

    try:
        if redis_client and papers:
            raw_list = [
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "abstract": p.abstract,
                    "authors": p.authors,
                    "year": p.year,
                    "source": p.source,
                    "url": p.url,
                    "citation_count": p.citation_count,
                    "has_code": p.has_code,
                    "journal": p.journal,
                }
                for p in papers
            ]
            await redis_client.setex(
                cache_key, settings.tool_cache_ttl_seconds, json.dumps(raw_list)
            )
            await redis_client.aclose()
    except Exception as exc:
        log.debug("pubmed_api.cache_write_error", error=str(exc))

    log.info("pubmed_api.fetched", count=len(papers), query=query[:50])
    return papers
