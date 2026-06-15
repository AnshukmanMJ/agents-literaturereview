"""Seed test papers into the vector store."""
from __future__ import annotations

import asyncio
import structlog

from src.graph.state import Paper
from src.rag.indexer import index_papers

log = structlog.get_logger(__name__)

TEST_PAPERS = [
    Paper(
        paper_id="test:1706.03762",
        title="Attention Is All You Need",
        abstract="We propose a new simple network architecture, the Transformer, based solely on attention mechanisms...",
        authors=["Vaswani, A.", "Shazeer, N.", "Parmar, N."],
        year=2017,
        source="arxiv",
        url="https://arxiv.org/abs/1706.03762",
        citation_count=50000,
        has_code=True,
        journal="NeurIPS 2017",
    ),
    Paper(
        paper_id="test:1810.04805",
        title="BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        abstract="We introduce BERT, which stands for Bidirectional Encoder Representations from Transformers...",
        authors=["Devlin, J.", "Chang, M.", "Lee, K.", "Toutanova, K."],
        year=2019,
        source="arxiv",
        url="https://arxiv.org/abs/1810.04805",
        citation_count=40000,
        has_code=True,
        journal="NAACL 2019",
    ),
]


async def seed() -> None:
    log.info("seed.start", count=len(TEST_PAPERS))
    await index_papers(TEST_PAPERS)
    log.info("seed.done")


if __name__ == "__main__":
    asyncio.run(seed())
