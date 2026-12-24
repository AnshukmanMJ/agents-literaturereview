#!/usr/bin/env python3
"""Search arXiv or PubMed and merge the results into one JSON file.

Contacts only export.arxiv.org and eutils.ncbi.nlm.nih.gov.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ARXIV = "https://export.arxiv.org/api/query"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ATOM = "{http://www.w3.org/2005/Atom}"
# arXiv asks for 3 s between calls; NCBI allows 3 calls per second without a key.
DELAY = {"arxiv": 3.0, "pubmed": 0.4}
# arXiv needs a field prefix; plain terms can hit any subject area.
_ARXIV_FIELD = re.compile(r"\b(?:abs|ti|au|all|id|cat|co|rn|jr):", re.IGNORECASE)
# Only these two hosts are ever contacted.
_ALLOWED_HOSTS = frozenset({"export.arxiv.org", "eutils.ncbi.nlm.nih.gov"})
# Caps to prevent memory exhaustion from an unexpectedly large API response.
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB
# Cap per-abstract length to limit prompt-injection surface from paper text.
MAX_ABSTRACT_CHARS = 4_000


def fetch(url: str, params: dict[str, object], delay: float) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname not in _ALLOWED_HOSTS:
        raise ValueError(f"fetch: host {parsed.hostname!r} not in allowlist")
    request = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": "literature-conflict-review/1.0"},
    )
    for attempt in range(3):
        time.sleep(delay * (2**attempt))
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError(
                        f"Response from {parsed.hostname} exceeded "
                        f"{MAX_RESPONSE_BYTES // 1_048_576} MB limit"
                    )
                return data
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503) or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")


def squash(text: str | None) -> str:
    # Strip ANSI CSI escape sequences (e.g. \x1b[31m) before individual control chars.
    text = re.sub(r"\x1b\[[^@-~]*[@-~]", "", text or "")
    # Strip remaining C0/C1 control characters that could affect terminal or LLM output.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_arxiv(xml: bytes) -> list[dict]:
    papers = []
    for entry in ET.fromstring(xml).findall(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id", "")
        if "/abs/" not in raw_id:  # arXiv reports query errors as an entry
            raise ValueError(f"arXiv: {squash(entry.findtext(f'{ATOM}summary'))}")
        arxiv_id = re.sub(r"v\d+$", "", raw_id.split("/abs/")[-1])
        papers.append({
            "id": f"arxiv:{arxiv_id}",
            "title": squash(entry.findtext(f"{ATOM}title")),
            "authors": [squash(a.findtext(f"{ATOM}name")) for a in entry.findall(f"{ATOM}author")],
            "year": int(entry.findtext(f"{ATOM}published", "0")[:4] or 0) or None,
            "venue": "arXiv",
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "abstract": squash(entry.findtext(f"{ATOM}summary"))[:MAX_ABSTRACT_CHARS],
        })
    return papers


def parse_pubmed(xml: bytes) -> list[dict]:
    papers = []
    for article in ET.fromstring(xml).findall("PubmedArticle"):
        # Exact path: reference lists inside a record hold other papers' PMIDs.
        pmid = article.findtext("MedlineCitation/PMID", "")
        body = article.find("MedlineCitation/Article")
        if not pmid or body is None:
            continue
        # itertext keeps words inside <i>, <sup> and similar tags.
        sections = []
        for part in body.findall("Abstract/AbstractText"):
            label = part.get("Label")
            sections.append((f"{label}: " if label else "") + squash("".join(part.itertext())))
        title = body.find("ArticleTitle")
        date = body.find("Journal/JournalIssue/PubDate")
        year = re.search(r"\d{4}", " ".join(date.itertext())) if date is not None else None
        papers.append({
            "id": f"pmid:{pmid}",
            "title": squash("".join(title.itertext())) if title is not None else "",
            "authors": [
                squash(f"{a.findtext('ForeName', '')} {a.findtext('LastName', '')}")
                or squash(a.findtext("CollectiveName"))
                for a in body.findall("AuthorList/Author")
            ],
            "year": int(year.group()) if year else None,
            "venue": squash(body.findtext("Journal/Title")),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "abstract": " ".join(sections)[:MAX_ABSTRACT_CHARS],
        })
    return papers


def search(source: str, query: str, limit: int) -> list[dict]:
    delay = DELAY[source]
    if source == "arxiv":
        if not _ARXIV_FIELD.search(query):
            print(
                f"WARNING: arXiv query {query!r} has no field prefix "
                "(abs:, ti:, all:, etc.) — unqualified terms can return unrelated results.",
                file=sys.stderr,
            )
        params = {"search_query": query, "max_results": limit, "sortBy": "relevance"}
        return parse_arxiv(fetch(ARXIV, params, delay))
    params = {"db": "pubmed", "term": query, "retmax": limit, "retmode": "json", "sort": "relevance"}
    ids = json.loads(fetch(f"{EUTILS}/esearch.fcgi", params, delay))["esearchresult"].get("idlist", [])
    if not ids:
        return []
    params = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
    return parse_pubmed(fetch(f"{EUTILS}/efetch.fcgi", params, delay))


def merge(existing: list[dict], new: list[dict], query: str) -> int:
    """Add new papers in place. The same title from both sources counts once."""
    def title_key(paper: dict) -> str:
        return re.sub(r"\W+", "", paper["title"].lower())

    by_key: dict[str, dict] = {p["id"]: p for p in existing}
    for p in existing:
        tk = title_key(p)
        if tk:  # empty title_key would cause unrelated papers to collide
            by_key.setdefault(tk, p)
    added = 0
    for paper in new:
        tk = title_key(paper)
        known = by_key.get(paper["id"]) or (by_key.get(tk) if tk else None)
        if known:
            if query not in known["queries"]:
                known["queries"].append(query)
            continue
        paper["queries"] = [query]
        existing.append(paper)
        by_key[paper["id"]] = paper
        if tk:
            by_key[tk] = paper
        added += 1
    return added


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(DELAY), required=True)
    parser.add_argument("--query", action="append", required=True, help="repeat for more queries")
    parser.add_argument("--max", type=int, default=10, help="results per query (default 10)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    papers = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else []
    failed = False
    for query in args.query:
        try:
            found = search(args.source, query, args.max)
        except (OSError, ValueError, KeyError, ET.ParseError) as exc:
            print(f"FAILED {args.source} {query!r}: {exc}", file=sys.stderr)
            failed = True
            continue
        print(f"{args.source} {query!r}: {len(found)} found, {merge(papers, found, query)} new")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(papers)} papers in {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
