# File formats

## claims.json

A list. Each claim is one finding from one paper.

```json
[
  {
    "id": "c1",
    "paper_id": "pmid:12345678",
    "subject": "vitamin D supplementation",
    "outcome": "fracture risk",
    "direction": "no_effect",
    "claim": "Supplementation did not lower fracture risk.",
    "method": "randomised controlled trial",
    "sample": "25,871 adults",
    "metric": "hazard ratio",
    "value": "0.98 (95% CI 0.89-1.08)",
    "source": "abstract",
    "quote": "exact words copied from the paper"
  }
]
```

- `direction`: `increase`, `decrease`, `no_effect`, `mixed` or `other`, always for the outcome as named. Use one polarity: don't call it "accuracy" in one claim and "error rate" in another.
- `source`: `abstract` or `full_text`. For `full_text`, save the text in `texts/` with `:` and `/` in the paper id replaced by `_`, such as `texts/pmid_12345678.txt`.
- `method`, `sample`, `metric`, `value`: `null` when the paper doesn't say.

## conflicts.json

A list, `[]` if there are none.

```json
[
  {
    "claim_a": "c1",
    "claim_b": "c7",
    "type": "scope",
    "explanation": "c1 studied healthy adults; c7 studied care home residents with deficiency.",
    "would_resolve": "A trial stratified by baseline vitamin D level."
  }
]
```

`type`: `direct`, `methodology`, `measurement`, `scope` or `temporal`.
