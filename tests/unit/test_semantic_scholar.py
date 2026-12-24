"""Tests for src/tools/semantic_scholar.py."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Stub heavy optional dependencies so this test runs without the full app stack.
_lc_messages = MagicMock()
_lc_messages.BaseMessage = object
sys.modules.setdefault("langchain_core", MagicMock())
sys.modules.setdefault("langchain_core.messages", _lc_messages)
sys.modules.setdefault("typing_extensions", __import__("typing_extensions"))

import httpx  # noqa: E402  (must come after sys.modules patching)
from src.tools.semantic_scholar import fetch_references, _BASE  # noqa: E402


REFERENCES_RESPONSE = {
    "data": [
        {
            "citedPaper": {
                "paperId": "abc123",
                "title": "Attention Is All You Need",
                "abstract": "The dominant sequence transduction models are based on complex recurrent networks.",
                "authors": [{"name": "Ashish Vaswani"}, {"name": "Noam Shazeer"}],
                "year": 2017,
                "externalIds": {"ArXiv": "1706.03762"},
                "citationCount": 90000,
            }
        },
        {
            "citedPaper": {
                "paperId": "def456",
                "title": "",  # no title — should be skipped
                "abstract": None,
                "authors": [],
                "year": None,
                "externalIds": {},
                "citationCount": 0,
            }
        },
    ]
}


def _mock_client(response_body: dict, status_code: int = 200) -> MagicMock:
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = status_code
    mock_resp.json.return_value = response_body
    mock_resp.raise_for_status = MagicMock()
    if status_code >= 400:
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=mock_resp
        )
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    return mock_client


@pytest.mark.asyncio
async def test_fetch_references_uses_references_endpoint():
    """Regression: the old code called /citations which uses 'citingPaper', not 'citedPaper'."""
    captured_url: list[str] = []

    async def fake_get(url: str, **kwargs: object) -> MagicMock:
        captured_url.append(url)
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": []}
        return mock_resp

    mock_client = AsyncMock()
    mock_client.get = fake_get
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("src.tools.semantic_scholar.httpx.AsyncClient", return_value=mock_client):
        await fetch_references("arxiv:1706.03762")

    assert captured_url, "No request was made"
    assert "/references" in captured_url[0], (
        f"Expected /references endpoint, got: {captured_url[0]}"
    )
    assert "/citations" not in captured_url[0]


@pytest.mark.asyncio
async def test_fetch_references_parses_cited_paper_fields():
    mock_client = _mock_client(REFERENCES_RESPONSE)
    with patch("src.tools.semantic_scholar.httpx.AsyncClient", return_value=mock_client):
        papers = await fetch_references("arxiv:1706.03762")

    assert len(papers) == 1  # second entry has no title and must be skipped
    p = papers[0]
    assert p.title == "Attention Is All You Need"
    assert p.year == 2017
    assert "Ashish Vaswani" in p.authors
    assert p.paper_id == "ss:1706.03762"  # ArXiv ID preferred
    assert p.citation_count == 90000


@pytest.mark.asyncio
async def test_fetch_references_maps_pmid_prefix():
    """Regression: 'pmid:12345' was stripped to '12345', an invalid S2 lookup."""
    captured_url: list[str] = []

    async def fake_get(url: str, **kwargs: object) -> MagicMock:
        captured_url.append(url)
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": []}
        return mock_resp

    mock_client = AsyncMock()
    mock_client.get = fake_get
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("src.tools.semantic_scholar.httpx.AsyncClient", return_value=mock_client):
        await fetch_references("pmid:12345678")

    assert "PMID:12345678" in captured_url[0], (
        f"Expected PMID: prefix in URL, got: {captured_url[0]}"
    )


@pytest.mark.asyncio
async def test_fetch_references_returns_empty_on_http_error():
    mock_client = _mock_client({}, status_code=404)
    with patch("src.tools.semantic_scholar.httpx.AsyncClient", return_value=mock_client):
        papers = await fetch_references("arxiv:1706.03762")
    assert papers == []
