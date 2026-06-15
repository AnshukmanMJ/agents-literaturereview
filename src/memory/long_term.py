from __future__ import annotations

import structlog
from sqlalchemy import text

from src.tools.vector_store import get_session
from src.rag.embedder import embed_text

log = structlog.get_logger(__name__)


async def persist_review_summary(
    query_hash: str,
    run_id: str,
    review_text: str,
    research_gaps: list[str],
) -> None:
    embedding = await embed_text(review_text[:2000])
    gaps_str = "\n".join(research_gaps)

    async with get_session() as session:
        try:
            await session.execute(
                text(
                    """
                    INSERT INTO review_summaries
                        (query_hash, run_id, summary, gaps, embedding)
                    VALUES
                        (:query_hash, :run_id, :summary, :gaps, :embedding)
                    ON CONFLICT (run_id) DO NOTHING
                    """
                ),
                {
                    "query_hash": query_hash,
                    "run_id": run_id,
                    "summary": review_text[:4000],
                    "gaps": gaps_str,
                    "embedding": embedding,
                },
            )
            await session.commit()
            log.info("long_term.persisted", run_id=run_id)
        except Exception as exc:
            log.error("long_term.persist_error", error=str(exc))


async def retrieve_similar_reviews(
    query: str,
    top_k: int = 3,
) -> list[dict[str, object]]:
    embedding = await embed_text(query)

    async with get_session() as session:
        try:
            result = await session.execute(
                text(
                    """
                    SELECT query_hash, run_id, summary, gaps,
                           1 - (embedding <=> :embedding) AS similarity
                    FROM review_summaries
                    ORDER BY embedding <=> :embedding
                    LIMIT :top_k
                    """
                ),
                {"embedding": embedding, "top_k": top_k},
            )
            return [
                {
                    "query_hash": row.query_hash,
                    "run_id": row.run_id,
                    "summary": row.summary,
                    "gaps": row.gaps,
                    "similarity": row.similarity,
                }
                for row in result.fetchall()
            ]
        except Exception as exc:
            log.error("long_term.retrieve_error", error=str(exc))
            return []
