# AI-Powered Scientific Literature Review Agent

> A production-grade multi-agent system that accepts any research question as input, autonomously decomposes it into sub-queries, retrieves and cross-references papers from ArXiv and PubMed, identifies methodological conflicts between studies, and synthesizes a structured literature review with citations.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-1C3A5E?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14-black?style=flat&logo=next.js&logoColor=white)
![Anthropic](https://img.shields.io/badge/Claude-Anthropic-D97757?style=flat)
![License](https://img.shields.io/badge/license-MIT-green?style=flat)

---

## Overview

This project implements a **Plan-and-Execute + RAG** agentic architecture applied to scientific literature. A Decomposer agent breaks a research question into orthogonal sub-queries; specialized Retriever agents hit ArXiv and PubMed in parallel; an Extractor agent pulls structured claims (methodology, dataset, metrics) from each paper; a Conflict Detector compares claims pairwise to surface contradictions; and a Synthesizer produces a structured review with consensus scores, research gaps, and full citations.

The system answers the question: *"How do you build an agent that reads 50 papers, finds where they disagree, and produces a review a researcher would actually trust?"*

---

## Applied Patterns

| Pattern | Implementation in This Project |
|---|---|
| **Plan-and-Execute** | `DecomposerAgent` converts the research question into 4–6 orthogonal sub-queries before any retrieval begins — no retrieval without a plan |
| **RAG over External APIs** | `RetrieverAgent` hits ArXiv and PubMed REST APIs, embeds abstracts via `text-embedding-3-small`, stores in pgvector, and re-ranks by cosine similarity before passing to extractors |
| **Structured Claim Extraction** | `ExtractorAgent` parses each paper into `PaperClaim` triples: `(subject, predicate, object, confidence, source_section)` — structured output via Claude tool use |
| **Conflict Detection** | `ConflictDetectorAgent` compares claims pairwise across papers; flags contradictions by type (methodology, scope, temporal) with a credibility-weighted confidence score |
| **Citation Graph Traversal** | Retrieved papers' reference lists are fetched and filtered by relevance score — surfaces foundational work the original query wouldn't find |
| **Consensus Scoring** | Each claim gets a `consensus_meter`: `strong` / `contested` / `emerging` — weighted by journal impact × citation count × recency decay |
| **Gap Detection** | Post-synthesis pass identifies sub-queries with zero or thin paper coverage and surfaces them explicitly as research gaps |
| **LLM-as-Judge Evaluation** | `evaluation/judge.py` scores the final review on five rubric dimensions (accuracy, coverage, conflict fidelity, citation quality, clarity) |
| **Hard Turn Limits** | Every cycle decrements a counter — the graph always terminates, never hangs on a slow API |
| **Tool Result Immutability** | `state["retrieved_papers"]` and `state["extracted_claims"]` are append-only — execution trace is fully auditable |

---

## Architecture

```
Research Question
        │
        ▼
┌───────────────────┐
│  Decomposer Agent  │  ← breaks question into 4–6 sub-queries
└────────┬──────────┘
         │ sub_queries[]
    ┌────┴────────────────────────┐
    ▼                             ▼
┌──────────┐               ┌──────────┐
│  ArXiv   │               │  PubMed  │   ← parallel retrieval per sub-query
│ Retriever│               │ Retriever│
└────┬─────┘               └────┬─────┘
     │                          │
     └──────────┬───────────────┘
                │ retrieved_papers[]
                ▼
        ┌───────────────┐
        │  Extractor    │  ← pulls PaperClaim triples per paper
        │    Agent      │
        └───────┬───────┘
                │ extracted_claims[]
                ▼
        ┌───────────────┐
        │   Conflict    │  ← pairwise comparison, credibility weighting
        │   Detector    │
        └───────┬───────┘
                │ conflicts[], consensus_scores{}
                ▼
        ┌───────────────┐
        │  Guardrails   │  ← scores 4 dimensions, routes back on failure
        │     Node      │
        └───────┬───────┘
                │ passes rubric (all dims ≥ 0.7)
                ▼
        ┌───────────────┐
        │  Synthesizer  │  ← structured review, gap detection, citations
        │    Agent      │
        └───────┬───────┘
                │
                ▼
        ┌───────────────┐
        │ Output + RAG  │  ← pgvector persistence for future queries
        │   Memory      │
        └───────────────┘
```

---

## Features

- **Plan-and-Execute Decomposition** — research question → orthogonal sub-queries before any retrieval
- **Dual-Source Retrieval** — ArXiv (CS/ML/Physics) and PubMed (biomedical) with semantic re-ranking
- **Citation Graph Traversal** — multi-hop reference fetching to surface foundational papers
- **Structured Claim Extraction** — `(subject, predicate, object, confidence)` triples via Claude tool use
- **Typed Conflict Detection** — methodology / scope / temporal conflict classification with credibility weighting
- **Consensus Meter** — per-claim consensus score: `strong` / `contested` / `emerging`
- **Research Gap Detection** — explicit identification of sub-queries with thin or zero coverage
- **Reproducibility Flags** — Papers With Code API integration to surface code/data availability
- **Guardrails with Self-Correction** — LLM-scored reflection node with up to 2 retry cycles
- **Dual-Layer Memory** — in-context distillation + pgvector long-term persistence keyed by `(query_hash, run_id)`
- **Redis Paper Cache** — SHA256-keyed cache with 24h TTL to avoid redundant API calls
- **FastAPI Async Job Queue** — non-blocking `POST /review/run` → poll `GET /review/{job_id}`
- **Next.js Review UI** — structured review display with conflict highlights, consensus badges, and citations table
- **LLM-as-Judge Evaluation** — five-dimension scoring suite with JSON benchmark cases

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Framework | LangGraph 0.2+ (`StateGraph`, conditional edges, async nodes) |
| LLM Provider | Anthropic Claude (`claude-opus-4-8` / `claude-haiku-4-5-20251001`) |
| Embeddings | `text-embedding-3-small` (OpenAI) via `langchain-openai` |
| ArXiv Retrieval | `arxiv` Python SDK + REST API |
| PubMed Retrieval | NCBI E-utilities REST API (Entrez) |
| Citation Graph | Semantic Scholar Open Research Corpus API |
| Reproducibility | Papers With Code REST API |
| API Server | FastAPI + Uvicorn (async) |
| Frontend | Next.js 14, Tailwind CSS |
| Vector Store | PostgreSQL 16 + pgvector |
| Tool Cache | Redis 7 |
| Validation | Pydantic v2 |
| Logging | structlog |
| Testing | pytest-asyncio, pytest-timeout |

---

## Project Structure

```
lit_review_agent/
├── src/
│   ├── graph/
│   │   ├── state.py                  # ReviewAgentState TypedDict — single source of truth
│   │   ├── supervisor.py             # Routing node: dispatches agents, enforces turn limits
│   │   ├── guardrails.py             # Reflection node: 4-dimension LLM scoring
│   │   ├── router.py                 # Conditional edge logic
│   │   ├── graph_builder.py          # StateGraph assembly + CLI entry point
│   │   └── nodes/
│   │       ├── decomposer.py         # Question → sub-queries via structured output
│   │       ├── arxiv_retriever.py    # ArXiv API + semantic re-ranking
│   │       ├── pubmed_retriever.py   # NCBI Entrez API + semantic re-ranking
│   │       ├── citation_traverser.py # Multi-hop reference graph fetcher
│   │       ├── extractor.py          # PaperClaim triple extraction per paper
│   │       ├── conflict_detector.py  # Pairwise claim comparison + credibility weighting
│   │       └── synthesizer.py        # Structured review + gap detection + citations
│   ├── tools/
│   │   ├── arxiv_api.py              # ArXiv SDK wrapper with Redis cache
│   │   ├── pubmed_api.py             # NCBI Entrez wrapper with Redis cache
│   │   ├── semantic_scholar.py       # Citation graph traversal client
│   │   ├── papers_with_code.py       # Reproducibility flag fetcher
│   │   └── vector_store.py           # pgvector read/write helpers
│   ├── rag/
│   │   ├── embedder.py               # text-embedding-3-small wrapper
│   │   ├── retriever.py              # Cosine similarity re-ranking over pgvector
│   │   └── indexer.py                # Paper ingestion + chunk storage
│   ├── memory/
│   │   ├── short_term.py             # In-context distillation at message cap
│   │   └── long_term.py              # pgvector persistence layer
│   ├── api/
│   │   ├── main.py                   # FastAPI app
│   │   ├── routes/review.py          # POST /review/run, GET /review/{job_id}
│   │   └── schemas.py                # Pydantic v2 request/response models
│   └── evaluation/
│       ├── judge.py                  # LLM-as-judge scorer
│       ├── metrics.py                # Retrieval precision, conflict recall, cost tracking
│       └── benchmarks/test_cases.json
├── frontend/                         # Next.js review UI
├── tests/
│   ├── unit/                         # State, routing, extractor, conflict detector
│   └── integration/                  # Full graph run with mocked APIs and LLM
├── scripts/
│   ├── setup_db.py                   # pgvector schema init
│   └── seed_test_data.py
├── docs/
│   ├── architecture.md
│   ├── state_schema.md
│   ├── agent_registry.md
│   └── evaluation_rubrics.md
├── docker-compose.yml                # PostgreSQL + Redis
└── pyproject.toml
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- Docker (for PostgreSQL + Redis)
- [Anthropic API key](https://console.anthropic.com) (Claude models)
- OpenAI API key (embeddings only — `text-embedding-3-small`)

### 1 — Clone and install

```bash
git clone https://github.com/<your-handle>/lit-review-agent.git
cd lit-review-agent

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2 — Configure environment

```bash
cp .env.example .env
# Edit .env — add ANTHROPIC_API_KEY and OPENAI_API_KEY
```

### 3 — Start infrastructure

```bash
docker-compose up -d
python scripts/setup_db.py
```

### 4 — Run the agent (CLI)

```bash
python -m src.graph.graph_builder \
  --query "What are the methodological differences between BERT and GPT-style pretraining on downstream NLP tasks?" \
  --domain cs.CL \
  --max_papers 30
```

### 5 — Run the API + UI

```bash
# Terminal 1 — backend
uvicorn src.api.main:app --reload --port 8000

# Terminal 2 — frontend
cd frontend && npm install && npm run dev
# → open http://localhost:3000
```

---

## API Reference

### Submit a review job

```http
POST /review/run
Content-Type: application/json

{
  "query": "What are the conflicting findings on transformer attention mechanisms for long-context tasks?",
  "domain": "cs.CL",
  "max_papers": 40,
  "retrieval_sources": ["arxiv", "pubmed"],
  "enable_citation_traversal": true
}
```

Returns `202 Accepted` with a `job_id`.

### Poll for results

```http
GET /review/{job_id}
```

Returns `status` (`running` | `completed` | `failed`) and, when complete, the full structured review, conflict report, and citations.

---

## State Schema

```python
class ReviewAgentState(TypedDict):
    # Inputs
    query: str
    domain: str                          # e.g. "cs.CL", "q-bio", "medicine"
    max_papers: int
    retrieval_sources: list[str]         # ["arxiv", "pubmed"]
    enable_citation_traversal: bool

    # Plan
    sub_queries: list[str]               # Set by DecomposerAgent
    supervisor_turns: int
    agent_turns: dict[str, int]
    status: Literal["running", "completed", "failed", "max_turns_exceeded"]

    # Retrieval
    retrieved_papers: list[Paper]        # Append-only
    paper_embeddings: dict[str, list[float]]  # paper_id → embedding vector

    # Extraction
    extracted_claims: list[PaperClaim]   # Append-only
    credibility_scores: dict[str, float] # paper_id → score

    # Conflict analysis
    conflicts: list[ConflictReport]
    consensus_scores: dict[str, ConsensusLevel]  # claim_key → strong/contested/emerging
    research_gaps: list[str]

    # Guardrails
    guardrail_failures: int
    last_guardrail_result: GuardrailResult | None

    # Output
    messages: list[BaseMessage]          # Distilled at SHORT_TERM_MESSAGE_CAP
    final_review: str | None
    citations: list[Citation]
    run_metadata: RunMetadata
```

---

## Agent Registry

| Agent | Trigger | Tools | Model | Output |
|---|---|---|---|---|
| `decomposer` | Always first | None (structured output) | Opus | `sub_queries[]` |
| `arxiv_retriever` | `"arxiv"` in sources | `arxiv_api` (parallel per sub-query) | Haiku | `retrieved_papers[]` |
| `pubmed_retriever` | `"pubmed"` in sources | `pubmed_api` (parallel per sub-query) | Haiku | `retrieved_papers[]` |
| `citation_traverser` | `enable_citation_traversal=True` | `semantic_scholar` | Haiku | Extended `retrieved_papers[]` |
| `extractor` | After retrieval | `papers_with_code` | Haiku | `extracted_claims[]` |
| `conflict_detector` | After extraction | None (LLM reasoning) | Sonnet | `conflicts[]`, `consensus_scores{}` |
| `synthesizer` | Guardrails pass | None (synthesis only) | Opus | `final_review`, `research_gaps[]` |

---

## Guardrails Rubric

Every agent output is scored before reaching the synthesizer. All four dimensions must score ≥ 0.7 to pass:

| Dimension | Description |
|---|---|
| `retrieval_relevance` | Retrieved papers actually address the sub-query? |
| `claim_extraction_fidelity` | Extracted claims are grounded in paper text, not hallucinated? |
| `conflict_classification_accuracy` | Flagged conflicts are real contradictions, not superficial differences? |
| `coverage_completeness` | Did the agent address all assigned sub-queries? |

Failing outputs re-route to the supervisor for retry. After 2 failures the run exits with `status: "failed"`.

---

## Model Selection Strategy

| Task | Model | Reason |
|---|---|---|
| Sub-query decomposition | `claude-opus-4-8` | High-reasoning decomposition, sets quality ceiling for entire run |
| ArXiv / PubMed retrieval routing | `claude-haiku-4-5-20251001` | Fast classification of query → API params |
| Claim extraction | `claude-haiku-4-5-20251001` | Structured JSON output from paper text, high volume |
| Guardrails reflection | `claude-sonnet-4-6` | Nuanced hallucination and fidelity detection |
| Conflict detection | `claude-sonnet-4-6` | Cross-paper reasoning requires more than Haiku |
| Final synthesis | `claude-opus-4-8` | Multi-paper synthesis, long-form structured output |

---

## Evaluation

Run the LLM-as-judge evaluation suite against included benchmark cases:

```bash
python -m src.evaluation.judge \
  --suite tests/evaluation/benchmarks/test_cases.json
```

### Benchmark Topics
- BERT vs GPT pretraining methodology conflicts (CS/NLP)
- mRNA vaccine efficacy across age cohorts (Biomedical)
- Transformer attention scaling laws (CS/ML)

### Target Thresholds

| Metric | Target |
|---|---|
| Retrieval precision@10 | ≥ 80% |
| Conflict recall (vs human-labeled) | ≥ 75% |
| Review factual grounding | ≥ 85% |
| End-to-end latency p95 | ≤ 90s |
| Token cost per review (30 papers) | ≤ $0.50 |
| Max turn termination coverage | 100% |

---

## Testing

```bash
pytest tests/unit/ -v           # State, decomposer, extractor, conflict detector, router
pytest tests/integration/ -v    # Full graph run with mocked APIs and LLM responses
```

---

## Configuration

All settings read from `.env` via `pydantic-settings`:

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Anthropic API key (required) |
| `OPENAI_API_KEY` | — | OpenAI key for embeddings (required) |
| `DECOMPOSER_MODEL` | `claude-opus-4-8` | Model for sub-query decomposition |
| `RETRIEVER_MODEL` | `claude-haiku-4-5-20251001` | Model for retrieval routing |
| `EXTRACTOR_MODEL` | `claude-haiku-4-5-20251001` | Model for claim extraction |
| `CONFLICT_MODEL` | `claude-sonnet-4-6` | Model for conflict detection |
| `SYNTHESIS_MODEL` | `claude-opus-4-8` | Model for final review generation |
| `GUARDRAILS_MODEL` | `claude-sonnet-4-6` | Model for reflection scoring |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `EMBEDDING_DIM` | `1536` | Embedding dimension |
| `MAX_PAPERS_PER_QUERY` | `10` | Papers fetched per sub-query |
| `CITATION_HOP_DEPTH` | `1` | How many reference hops to traverse |
| `MAX_SUPERVISOR_TURNS` | `10` | Hard stop on supervisor routing cycles |
| `MAX_SUBAGENT_TURNS` | `3` | Hard stop per agent |
| `SHORT_TERM_MESSAGE_CAP` | `20` | Triggers in-context distillation |
| `TOOL_CACHE_TTL_SECONDS` | `86400` | Redis cache TTL (24h) |
| `DATABASE_URL` | localhost | PostgreSQL connection string |
| `REDIS_URL` | localhost | Redis connection string |

---

## Development Phases

- [ ] Phase 1: State schema + graph skeleton + decomposer node
- [ ] Phase 2: ArXiv retriever + pgvector indexing + cosine re-ranking
- [ ] Phase 3: PubMed retriever + Semantic Scholar citation traversal
- [ ] Phase 4: Extractor agent + `PaperClaim` triple schema
- [ ] Phase 5: Conflict detector + credibility weighting + consensus scoring
- [ ] Phase 6: Guardrails reflection node + self-correction loop
- [ ] Phase 7: Synthesizer + research gap detection + citation engine
- [ ] Phase 8: Short/long-term memory sync (pgvector)
- [ ] Phase 9: FastAPI wrapper + async job queue
- [ ] Phase 10: Next.js review UI with conflict highlights + consensus badges
- [ ] Phase 11: Evaluation suite + LLM-as-judge benchmarks
- [ ] Phase 12: Docker + observability (LangSmith tracing)

---

## Anti-Patterns to Avoid

- Never retrieve papers before the decomposer has set `sub_queries` — blind retrieval produces low-precision results
- Never mutate `state["retrieved_papers"]` or `state["extracted_claims"]` — append only
- Never call LLM APIs outside of node functions — no top-level inference
- Never store API keys in state — use env vars via `config.py` only
- Never skip the guardrails node — all agent outputs route through it
- Never allow unbounded loops — always check turn counters
- Never use `time.sleep()` — use `asyncio.sleep()` exclusively
- Never catch bare `except:` — always catch specific exceptions and log via `structlog`

---

## License

MIT
