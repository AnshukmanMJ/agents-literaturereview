from __future__ import annotations

import asyncio
import structlog

from src.graph.state import Paper
from src.rag.embedder import embed_batch
from src.tools.vector_store import upsert_paper_embedding

log = structlog.get_logger(__name__)


async def index_papers(papers: list[Paper]) -> dict[str, list[float]]:
    texts = [f"{p.title}\n\n{p.abstract}" for p in papers]
    embeddings = await embed_batch(texts)

    paper_embeddings: dict[str, list[float]] = {}
    tasks = []
    for paper, emb in zip(papers, embeddings, strict=True):
        paper_embeddings[paper.paper_id] = emb
        tasks.append(
            upsert_paper_embedding(
                paper.paper_id,
                emb,
                {
                    "title": paper.title,
                    "year": paper.year,
                    "source": paper.source,
                    "url": paper.url,
                },
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)
    for exc in results:
        if isinstance(exc, Exception):
            log.error("indexer.upsert_error", error=str(exc))

    log.info("indexer.done", count=len(papers))
    return paper_embeddings
