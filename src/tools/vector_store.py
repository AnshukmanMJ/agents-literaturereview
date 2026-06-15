from __future__ import annotations

import structlog
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text

from src.config import settings

log = structlog.get_logger(__name__)

_engine: AsyncEngine | None = None
_session_factory: sessionmaker | None = None  # type: ignore[type-arg]


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    return _engine


def get_session() -> AsyncSession:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(  # type: ignore[call-overload]
            get_engine(), class_=AsyncSession, expire_on_commit=False
        )
    return _session_factory()


async def upsert_paper_embedding(
    paper_id: str,
    embedding: list[float],
    metadata: dict[str, object],
) -> None:
    async with get_session() as session:
        try:
            await session.execute(
                text(
                    """
                    INSERT INTO paper_embeddings (paper_id, embedding, metadata)
                    VALUES (:paper_id, :embedding, :metadata)
                    ON CONFLICT (paper_id) DO UPDATE
                    SET embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata
                    """
                ),
                {
                    "paper_id": paper_id,
                    "embedding": embedding,
                    "metadata": metadata,
                },
            )
            await session.commit()
        except Exception as exc:
            log.error("vector_store.upsert_error", error=str(exc))


async def similarity_search(
    query_embedding: list[float],
    top_k: int = 10,
) -> list[dict[str, object]]:
    async with get_session() as session:
        try:
            result = await session.execute(
                text(
                    """
                    SELECT paper_id, metadata,
                           1 - (embedding <=> :embedding) AS similarity
                    FROM paper_embeddings
                    ORDER BY embedding <=> :embedding
                    LIMIT :top_k
                    """
                ),
                {"embedding": query_embedding, "top_k": top_k},
            )
            return [
                {"paper_id": row.paper_id, "metadata": row.metadata, "similarity": row.similarity}
                for row in result.fetchall()
            ]
        except Exception as exc:
            log.error("vector_store.search_error", error=str(exc))
            return []
