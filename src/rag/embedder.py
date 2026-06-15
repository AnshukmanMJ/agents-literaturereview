from __future__ import annotations

import structlog
from openai import AsyncOpenAI

from src.config import settings

log = structlog.get_logger(__name__)

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


async def embed_text(text: str) -> list[float]:
    try:
        response = await _get_client().embeddings.create(
            model=settings.embedding_model,
            input=text[:8000],
        )
        return response.data[0].embedding
    except Exception as exc:
        log.error("embedder.error", error=str(exc))
        return [0.0] * settings.embedding_dim


async def embed_batch(texts: list[str]) -> list[list[float]]:
    try:
        response = await _get_client().embeddings.create(
            model=settings.embedding_model,
            input=[t[:8000] for t in texts],
        )
        return [item.embedding for item in response.data]
    except Exception as exc:
        log.error("embedder.batch_error", error=str(exc))
        return [[0.0] * settings.embedding_dim for _ in texts]
