#!/usr/bin/env python3
"""Check a review folder: quotes, citations and conflicts. No network access."""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

DIRECTIONS = {"increase", "decrease", "no_effect", "mixed", "other"}
TYPES = {"direct", "methodology", "measurement", "scope", "temporal"}
CITATION = re.compile(r"(?:arxiv|pmid):[\w./-]*\w", re.IGNORECASE)


def normal(text: str) -> str:
    """Ignore case, spacing and typographic variants, which copying often changes."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    return re.sub(r"\s+", " ", text).strip()


def check(folder: Path) -> list[str]:
    def load(name: str) -> list[dict]:
        return json.loads((folder / name).read_text(encoding="utf-8"))

    errors: list[str] = []
    papers = {p["id"]: p for p in load("papers.json")}
    claims: dict[str, dict] = {}

    for claim in load("claims.json"):
        cid = claim["id"]
        if cid in claims:
            errors.append(f"{cid}: duplicate claim id")
        claims[cid] = claim
        if claim["direction"] not in DIRECTIONS:
            errors.append(f"{cid}: unknown direction {claim['direction']!r}")
        paper = papers.get(claim["paper_id"])
        if paper is None:
            errors.append(f"{cid}: paper {claim['paper_id']} was not retrieved")
            continue
        if claim["source"] == "abstract":
            text = paper["abstract"]
        elif claim["source"] == "full_text":
            path = folder / "texts" / (re.sub(r"[:/]", "_", claim["paper_id"]) + ".txt")
            if not path.exists():
                errors.append(f"{cid}: full text not saved at {path}")
                continue
            text = path.read_text(encoding="utf-8")
        else:
            errors.append(f"{cid}: unknown source {claim['source']!r}")
            continue
        quote = normal(claim["quote"])
        if not quote or quote not in normal(text):
            errors.append(f"{cid}: quote not found in the {claim['source']} of {claim['paper_id']}")

    for number, conflict in enumerate(load("conflicts.json"), 1):
        a, b = claims.get(conflict["claim_a"]), claims.get(conflict["claim_b"])
        if a is None or b is None:
            errors.append(f"conflict {number}: refers to a claim that doesn't exist")
        elif a["paper_id"] == b["paper_id"]:
            errors.append(f"conflict {number}: both claims come from {a['paper_id']}")
        if conflict["type"] not in TYPES:
            errors.append(f"conflict {number}: unknown type {conflict['type']!r}")

    known = {paper_id.lower() for paper_id in papers}
    review = (folder / "review.md").read_text(encoding="utf-8")
    cited = {c.lower() for c in CITATION.findall(review)}
    if not cited:
        errors.append("review.md: no citations found")
    errors += [f"review.md: cites {c}, which was not retrieved" for c in sorted(cited - known)]
    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: check.py REVIEW_FOLDER", file=sys.stderr)
        return 2
    try:
        errors = check(Path(sys.argv[1]))
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        print(f"Could not check: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for error in errors:
        print(f"ERROR {error}")
    print(f"{len(errors)} errors" if errors else "All checks passed")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
