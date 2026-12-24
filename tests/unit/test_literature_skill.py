"""Offline tests for the literature-conflict-review scripts."""
import json
import os
import sys
import unittest.mock
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("SKILL_ROOT", Path(__file__).parents[2] / "skills/literature-conflict-review"))
sys.path.insert(0, str(ROOT / "scripts"))
import check, pairs, papers  # noqa: E402

ARXIV = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1706.03762v7</id>
<published>2017-06-12T17:57:34Z</published><title>Attention Is
 All You Need</title><summary> A new  network. </summary><author><name>A Vaswani</name></author></entry></feed>"""
PUBMED = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article><Journal><JournalIssue>
<PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate></JournalIssue><Title>J Test</Title></Journal>
<ArticleTitle>Effect of <i>X</i> on Y</ArticleTitle><Abstract><AbstractText Label="METHODS">We ran it.</AbstractText>
<AbstractText Label="RESULTS">Risk fell by 10<sup>2</sup> units.</AbstractText></Abstract>
<AuthorList><Author><LastName>Doe</LastName><ForeName>Jo</ForeName></Author></AuthorList></Article></MedlineCitation>
<PubmedData><ReferenceList><Reference><ArticleIdList><ArticleId>999</ArticleId></ArticleIdList></Reference></ReferenceList></PubmedData>
</PubmedArticle></PubmedArticleSet>"""


def claim(cid, paper, direction="increase", subject="vitamin D supplements", outcome="fracture risk"):
    return {"id": cid, "paper_id": paper, "subject": subject, "outcome": outcome,
            "direction": direction, "source": "abstract", "quote": "Risk fell"}


def test_parse_arxiv():
    (p,) = papers.parse_arxiv(ARXIV)
    assert (p["id"], p["title"], p["year"], p["abstract"]) == (
        "arxiv:1706.03762", "Attention Is All You Need", 2017, "A new network.")


def test_arxiv_error_entry_is_raised():
    bad = ARXIV.replace(b"http://arxiv.org/abs/1706.03762v7", b"http://arxiv.org/api/errors#x")
    with pytest.raises(ValueError):
        papers.parse_arxiv(bad)


def test_parse_pubmed_keeps_nested_text_and_labels():
    (p,) = papers.parse_pubmed(PUBMED)
    assert p["id"] == "pmid:111" and p["year"] == 2019 and p["title"] == "Effect of X on Y"
    assert p["abstract"] == "METHODS: We ran it. RESULTS: Risk fell by 102 units."


def test_merge_dedupes_by_title_across_sources():
    store = []
    papers.merge(store, papers.parse_arxiv(ARXIV), "q1")
    twin = {**papers.parse_arxiv(ARXIV)[0], "id": "pmid:5", "title": "Attention is all you need."}
    assert papers.merge(store, [twin], "q2") == 0
    assert store[0]["queries"] == ["q1", "q2"]


def test_merge_empty_title_does_not_falsely_deduplicate():
    # Bug: empty title_key ("") collides across all untitled papers, so the second
    # untitled paper was silently dropped instead of being added as a new entry.
    store = []
    papers.merge(store, [{"id": "pmid:1", "title": ""}], "q1")
    added = papers.merge(store, [{"id": "pmid:2", "title": ""}], "q2")
    assert added == 1 and len(store) == 2


def test_arxiv_plain_query_warns_on_stderr(capsys):
    # Bug: a query without a field prefix (abs:, ti:, etc.) can return completely
    # unrelated arXiv papers with no indication anything is wrong.
    empty_feed = b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    with unittest.mock.patch.object(papers, "fetch", return_value=empty_feed):
        papers.search("arxiv", "vitamin D fracture risk", 5)
    assert "WARNING" in capsys.readouterr().err


def test_fetch_rejects_disallowed_host():
    with pytest.raises(ValueError, match="not in allowlist"):
        papers.fetch("https://evil.example.com/api", {}, 0)


def test_fetch_raises_on_oversized_response():
    big = b"x" * (papers.MAX_RESPONSE_BYTES + 1)
    with unittest.mock.patch("urllib.request.urlopen") as mock_open:
        mock_response = unittest.mock.MagicMock()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = unittest.mock.MagicMock(return_value=False)
        mock_response.read.return_value = big
        mock_open.return_value = mock_response
        with pytest.raises(ValueError, match="exceeded"):
            papers.fetch(papers.ARXIV, {}, 0)


def test_squash_strips_control_characters():
    assert papers.squash("hello\x00\x1b[31mworld") == "helloworld"


def test_abstract_capped_at_max_chars():
    long_summary = "A" * (papers.MAX_ABSTRACT_CHARS + 500)
    xml = (
        b'<feed xmlns="http://www.w3.org/2005/Atom">'
        b'<entry><id>http://arxiv.org/abs/1706.03762</id>'
        b'<published>2017-01-01T00:00:00Z</published>'
        b'<title>Test</title><summary>' + long_summary.encode() + b'</summary>'
        b'<author><name>A</name></author></entry></feed>'
    )
    (p,) = papers.parse_arxiv(xml)
    assert len(p["abstract"]) <= papers.MAX_ABSTRACT_CHARS


def test_pairs_cover_late_papers_and_rank_disagreement_first():
    # The original app compared only the first 20 combinations, so late papers were never reached.
    claims = [claim(f"c{i}", f"p{i}") for i in range(30)]
    claims[-1]["direction"] = "decrease"
    chosen, alone, _ = pairs.select(claims, 40)
    assert chosen[0]["directions_differ"] and not alone
    assert {c for p in chosen for c in (p["claim_a"], p["claim_b"])} == {c["id"] for c in claims}


def test_pairs_skip_same_paper_and_unrelated():
    claims = [claim("a", "p1"), claim("b", "p1"), claim("c", "p2", subject="caffeine")]
    chosen, alone, _ = pairs.select(claims, 10)
    assert chosen == [] and alone == ["a", "b", "c"]


@pytest.fixture
def folder(tmp_path):
    data = {"papers.json": [{"id": "pmid:1", "abstract": "Risk  fell a lot."}, {"id": "arxiv:cs/0101001", "abstract": "risk fell"}],
            "claims.json": [claim("c1", "pmid:1"), claim("c2", "arxiv:cs/0101001")],
            "conflicts.json": [{"claim_a": "c1", "claim_b": "c2", "type": "scope"}]}
    for name, value in data.items():
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / "review.md").write_text("Good [pmid:1; arxiv:cs/0101001].")
    return tmp_path


def test_check_passes(folder):
    assert check.check(folder) == []


def test_check_catches_invented_quote_and_citation(folder):
    claims = json.loads((folder / "claims.json").read_text())
    claims[0]["quote"] = "Risk doubled"
    (folder / "claims.json").write_text(json.dumps(claims))
    (folder / "review.md").write_text("Bad [pmid:777].")
    errors = "\n".join(check.check(folder))
    assert "c1: quote not found" in errors and "pmid:777" in errors
