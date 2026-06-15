"""Initialize pgvector schema."""
from __future__ import annotations

import asyncio
import structlog
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text

from src.config import settings

log = structlog.get_logger(__name__)


async def setup() -> None:
    engine = create_async_engine(settings.database_url)

    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS paper_embeddings (
                paper_id    TEXT PRIMARY KEY,
                embedding   vector(1536) NOT NULL,
                metadata    JSONB DEFAULT '{}',
                created_at  TIMESTAMPTZ DEFAULT NOW()
            )
        """))

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS review_summaries (
                run_id      TEXT PRIMARY KEY,
                query_hash  TEXT NOT NULL,
                summary     TEXT,
                gaps        TEXT,
                embedding   vector(1536),
                created_at  TIMESTAMPTZ DEFAULT NOW()
            )
        """))

        await conn.execute(text("""
            CREATE INDEX IF NOT EXISTS paper_embeddings_vec_idx
            ON paper_embeddings USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100)
        """))

        await conn.execute(text("""
            CREATE INDEX IF NOT EXISTS review_summaries_vec_idx
            ON review_summaries USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 50)
        """))

    log.info("setup_db.done")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(setup())
