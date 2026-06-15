from __future__ import annotations

import structlog
import numpy as np

from src.graph.state import Paper
from src.rag.embedder import embed_text
from src.tools.vector_store import similarity_search

log = structlog.get_logger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a)
    vb = np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


async def rerank_papers(
    query: str,
    papers: list[Paper],
    paper_embeddings: dict[str, list[float]],
    top_k: int = 10,
) -> list[Paper]:
    query_embedding = await embed_text(query)

    scored: list[tuple[float, Paper]] = []
    for paper in papers:
        emb = paper_embeddings.get(paper.paper_id)
        if emb:
            score = _cosine_similarity(query_embedding, emb)
            scored.append((score, paper))
        else:
            scored.append((0.0, paper))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:top_k]]


async def vector_search(query: str, top_k: int = 10) -> list[dict[str, object]]:
    query_embedding = await embed_text(query)
    return await similarity_search(query_embedding, top_k)
