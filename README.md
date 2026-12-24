# AI-Powered Scientific Literature Review Agent

> A production-grade multi-agent system that accepts any research question as input, autonomously decomposes it into sub-queries, retrieves and cross-references papers from ArXiv and PubMed, identifies methodological conflicts between studies, and synthesizes a structured literature review with citations.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-1C3A5E?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14-black?style=flat&logo=next.js&logoColor=white)
![OpenRouter](https://img.shields.io/badge/OpenRouter-Nemotron-6D28D9?style=flat)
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
| **Structured Claim Extraction** | `ExtractorAgent` parses each paper into `PaperClaim` triples: `(subject, predicate, object, confidence, source_section)` — structured JSON output |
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
- **Structured Claim Extraction** — `(subject, predicate, object, confidence)` triples via structured JSON output
- **Typed Conflict Detection** — methodology / scope / temporal conflict classification with credibility weighting
- **Consensus Meter** — per-claim consensus score: `strong` / `contested` / `emerging`
- **Research Gap Detection** — explicit identification of sub-queries with thin or zero coverage
- **Reproducibility Flags** — Papers With Code API integration to surface code/data availability
- **Guardrails with Self-Correction** — LLM-scored reflection node with up to 2 retry cycles
- **Dual-Layer Memory** — in-context distillation + pgvector long-term persistence keyed by `(query_hash, run_id)`
- **Redis Paper Cache** — SHA256-keyed cache with 24h TTL to avoid redundant API calls
- **FastAPI Async Job Queue** — non-blocking `POST /review/run` → poll `GET /review/{job_id}`
- **Session-Based Paper Chat** — upload PDFs or fetch ArXiv papers into persistent sessions; chat across visits
- **Next.js Review UI** — structured review display with conflict highlights, consensus badges, and citations table
- **LLM-as-Judge Evaluation** — five-dimension scoring suite with JSON benchmark cases

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Framework | LangGraph 0.2+ (`StateGraph`, conditional edges, async nodes) |
| LLM Provider | OpenRouter — Nemotron (`nvidia/llama-3.3-nemotron-super-49b-v1.5`, `nvidia/nemotron-3-nano-30b-a3b`) |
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
│   │   ├── embedder.py               # Embedding wrapper
│   │   ├── retriever.py              # Cosine similarity re-ranking over pgvector
│   │   └── indexer.py                # Paper ingestion + chunk storage
│   ├── memory/
│   │   ├── short_term.py             # In-context distillation at message cap
│   │   └── long_term.py              # pgvector persistence layer
│   ├── session/
│   │   ├── store.py                  # File-based session persistence
│   │   └── chat.py                   # Q&A over session papers
│   ├── api/
│   │   ├── main.py                   # FastAPI app
│   │   ├── routes/review.py          # POST /review/run, GET /review/{job_id}
│   │   ├── routes/sessions.py        # Session CRUD + upload + chat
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
- [OpenRouter API key](https://openrouter.ai) (LLM inference via Nemotron)
- OpenAI API key (embeddings only — `text-embedding-3-small`)

### 1 — Clone and install

```bash
git clone https://github.com/<your-handle>/agents-literaturereview.git
cd agents-literaturereview

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2 — Configure environment

```bash
cp .env.example .env
# Edit .env — set OPENROUTER_API_KEY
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

## Agent Skill

[`skills/literature-conflict-review`](skills/literature-conflict-review/SKILL.md) is a lightweight version of this workflow for Claude Code and other agents that support `SKILL.md`. It needs Python 3.9+ and no API keys, database or server.

```bash
mkdir -p ~/.claude/skills
cp -r skills/literature-conflict-review ~/.claude/skills/
```

Then ask your agent something like: *"Where do studies disagree on vitamin D and fracture risk?"*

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

### Session API

```http
POST /session                          # create session
GET  /session                          # list sessions
GET  /session/{id}                     # session detail + chat history
POST /session/{id}/upload/pdf          # upload PDF files
POST /session/{id}/upload/query        # search ArXiv and add papers
POST /session/{id}/chat                # ask a question about session papers
DELETE /session/{id}                   # delete session
```

---

## State Schema

```python
class ReviewAgentState(TypedDict):
    query: str
    domain: str
    max_papers: int
    retrieval_sources: list[str]
    enable_citation_traversal: bool
    sub_queries: list[str]
    supervisor_turns: int
    agent_turns: dict[str, int]
    status: Literal["running", "completed", "failed", "max_turns_exceeded"]
    retrieved_papers: list[Paper]        # append-only
    paper_embeddings: dict[str, list[float]]
    extracted_claims: list[PaperClaim]   # append-only
    credibility_scores: dict[str, float]
    conflicts: list[ConflictReport]
    consensus_scores: dict[str, ConsensusLevel]
    research_gaps: list[str]
    guardrail_failures: int
    last_guardrail_result: GuardrailResult | None
    messages: list[BaseMessage]
    final_review: str | None
    citations: list[Citation]
    run_metadata: RunMetadata
```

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

## Model Selection

| Task | Model |
|---|---|
| Sub-query decomposition | `nvidia/llama-3.3-nemotron-super-49b-v1.5` |
| Retrieval routing | `nvidia/nemotron-3-nano-30b-a3b` |
| Claim extraction | `nvidia/nemotron-3-nano-30b-a3b` |
| Guardrails reflection | `nvidia/llama-3.3-nemotron-super-49b-v1.5` |
| Conflict detection | `nvidia/llama-3.3-nemotron-super-49b-v1.5` |
| Final synthesis | `nvidia/llama-3.3-nemotron-super-49b-v1.5` |

All models accessed via [OpenRouter](https://openrouter.ai) using the OpenAI-compatible API.

---

## Configuration

All settings read from `.env` via `pydantic-settings`:

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | — | OpenRouter API key (required) |
| `OPENAI_API_KEY` | — | OpenAI key for embeddings (optional) |
| `DECOMPOSER_MODEL` | `nvidia/llama-3.3-nemotron-super-49b-v1.5` | Model for decomposition |
| `EXTRACTOR_MODEL` | `nvidia/nemotron-3-nano-30b-a3b` | Model for claim extraction |
| `CONFLICT_MODEL` | `nvidia/llama-3.3-nemotron-super-49b-v1.5` | Model for conflict detection |
| `SYNTHESIS_MODEL` | `nvidia/llama-3.3-nemotron-super-49b-v1.5` | Model for review generation |
| `GUARDRAILS_MODEL` | `nvidia/llama-3.3-nemotron-super-49b-v1.5` | Model for reflection scoring |
| `MAX_PAPERS_PER_QUERY` | `10` | Papers fetched per sub-query |
| `MAX_SUPERVISOR_TURNS` | `10` | Hard stop on supervisor routing cycles |
| `DATABASE_URL` | localhost | PostgreSQL connection string |
| `REDIS_URL` | localhost | Redis connection string |

---

## Testing

```bash
pytest tests/unit/ -v
pytest tests/integration/ -v
```

---

## License

[MIT](LICENSE)
