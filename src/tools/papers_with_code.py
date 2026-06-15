from __future__ import annotations

import structlog
import httpx

log = structlog.get_logger(__name__)

_BASE = "https://paperswithcode.com/api/v1"


async def check_reproducibility(paper_title: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{_BASE}/papers/",
                params={"q": paper_title[:80], "items_per_page": 1},
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if not results:
                return False
            return bool(results[0].get("proceeding"))
    except httpx.HTTPError as exc:
        log.debug("papers_with_code.error", error=str(exc))
        return False
