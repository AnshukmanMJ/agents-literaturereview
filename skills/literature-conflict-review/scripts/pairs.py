#!/usr/bin/env python3
"""Rank cross-paper claim pairs worth checking for conflict. No network access."""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

STOP = {"a", "an", "and", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
MIN_SIMILARITY = 0.2  # below this the claims are about different things


def tokens(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    # Dropping a plural "s" is enough here; a real stemmer would need a dependency.
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOP}


def overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def score(a: dict, b: dict) -> float:
    subject = overlap(tokens(a["subject"]), tokens(b["subject"]))
    outcome = overlap(tokens(a["outcome"]), tokens(b["outcome"]))
    # A product: sharing only a subject or only an outcome isn't comparable.
    return (subject * outcome) ** 0.5


def select(claims: list[dict], limit: int) -> tuple[list[dict], list[str], int]:
    ranked = []
    for a, b in combinations(claims, 2):
        if a["paper_id"] == b["paper_id"]:
            continue
        similarity = score(a, b)
        if similarity < MIN_SIMILARITY:
            continue
        differs = a["direction"] != b["direction"]
        ranked.append((similarity + (0.5 if differs else 0), a["id"], b["id"], similarity, differs))
    ranked.sort(key=lambda r: (-r[0], r[1], r[2]))

    # First pass gives each claim its best partner, so a few claims can't use up the budget.
    covered: set[str] = set()
    first, rest = [], []
    for row in ranked:
        if row[1] not in covered or row[2] not in covered:
            covered |= {row[1], row[2]}
            first.append(row)
        else:
            rest.append(row)
    chosen = sorted((first + rest)[:limit], key=lambda r: (-r[0], r[1], r[2]))
    pairs = [{"claim_a": r[1], "claim_b": r[2], "similarity": round(r[3], 2),
              "directions_differ": r[4]} for r in chosen]
    return pairs, [c["id"] for c in claims if c["id"] not in covered], len(ranked)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("claims", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max", type=int, default=60)
    args = parser.parse_args()

    claims = json.loads(args.claims.read_text(encoding="utf-8"))
    pairs, alone, total = select(claims, args.max)
    args.out.write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    print(f"{len(pairs)} of {total} comparable pairs written to {args.out}")
    if total > len(pairs):
        print(f"{total - len(pairs)} pairs left out. Raise --max to see them.")
    if alone:
        print(f"No comparable partner: {', '.join(alone)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
