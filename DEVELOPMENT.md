# AI-Powered Scientific Literature Review Agent
## Project: Multi-Agent Literature Review System with RAG + Conflict Detection
## Stack: Python 3.11+ · LangGraph · FastAPI · PostgreSQL + pgvector · Redis · Anthropic Claude

---

## Project Overview

A production-grade multi-agent system that accepts a research question, decomposes it into sub-queries, retrieves papers from ArXiv and PubMed, extracts structured claims, detects methodological conflicts between studies, and synthesizes a structured literature review with consensus scores and research gap analysis.

Pattern: **Plan-and-Execute + RAG** over ArXiv/PubMed.

---

## Directory Structure

```
lit_review_agent/
├── CLAUDE.md                          # This file
├── pyproject.toml
├── .env.example
├── docs/
│   ├── architecture.md
│   ├── state_schema.md
│   ├── agent_registry.md
│   └── evaluation_rubrics.md
├── src/
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py                   # ReviewAgentState TypedDict — single source of truth
│   │   ├── supervisor.py              # Routing node: dispatches agents, tracks turns
│   │   ├── guardrails.py              # Reflection node: 4-dimension LLM scoring
│   │   ├── router.py                  # Conditional edge logic
│   │   ├── graph_builder.py           # StateGraph assembly + CLI entry point
│   │   └── nodes/
│   │       ├── decomposer.py          # Question → sub-queries (structured output)
│   │       ├── arxiv_retriever.py     # ArXiv API + semantic re-ranking
│   │       ├── pubmed_retriever.py    # NCBI Entrez API + semantic re-ranking
│   │       ├── citation_traverser.py  # Multi-hop reference graph fetcher
│   │       ├── extractor.py           # PaperClaim triple extraction per paper
│   │       ├── conflict_detector.py   # Pairwise claim comparison + credibility weighting
│   │       └── synthesizer.py         # Structured review + gap detection + citations
│   ├── tools/
│   │   ├── arxiv_api.py               # arxiv SDK wrapper with Redis cache
│   │   ├── pubmed_api.py              # NCBI Entrez wrapper with Redis cache
│   │   ├── semantic_scholar.py        # Citation graph traversal client
│   │   ├── papers_with_code.py        # Reproducibility flag fetcher
│   │   └── vector_store.py            # pgvector read/write helpers
│   ├── rag/
│   │   ├── embedder.py                # text-embedding-3-small wrapper
│   │   ├── retriever.py               # Cosine similarity re-ranking over pgvector
│   │   └── indexer.py                 # Paper ingestion + chunk storage
│   ├── memory/
│   │   ├── short_term.py              # In-context distillation at message cap
│   │   └── long_term.py               # pgvector persistence layer
│   ├── api/
│   │   ├── main.py                    # FastAPI app entry point
│   │   ├── routes/
│   │   │   ├── review.py              # POST /review/run, GET /review/{job_id}
│   │   │   └── health.py
│   │   └── schemas.py                 # Pydantic v2 request/response models
│   ├── evaluation/
│   │   ├── judge.py                   # LLM-as-judge scorer
│   │   ├── metrics.py                 # Retrieval precision, conflict recall, cost tracking
│   │   └── benchmarks/
│   │       └── test_cases.json
│   └── config.py                      # Settings via pydantic-settings
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── scripts/
│   ├── setup_db.py                    # pgvector schema init
│   └── seed_test_data.py
├── frontend/                          # Next.js review UI
└── docker-compose.yml                 # PostgreSQL + Redis
```

---

## Bash Commands

```bash
# Environment setup
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Database
docker-compose up -d postgres redis
python scripts/setup_db.py

# Run API server
uvicorn src.api.main:app --reload --port 8000

# Run agent graph directly (CLI mode)
python -m src.graph.graph_builder \
  --query "What are the methodological differences between BERT and GPT pretraining?" \
  --domain cs.CL \
  --max_papers 30

# Tests
pytest tests/unit/ -v
pytest tests/integration/ -v --timeout=60
pytest tests/e2e/ -v --timeout=180

# Type checking
mypy src/ --strict

# Linting
ruff check src/ && ruff format src/

# Evaluation suite
python -m src.evaluation.judge --suite tests/evaluation/benchmarks/test_cases.json
```

---

## Core Architecture Constraints

### State Machine Rules
- **Single state object**: All agent data flows through `ReviewAgentState` (TypedDict in `src/graph/state.py`). Never pass data outside the state dict between nodes.
- **Plan before retrieval**: `DecomposerAgent` MUST set `state["sub_queries"]` before any retriever node runs. The router enforces this.
- **Append-only lists**: `state["retrieved_papers"]` and `state["extracted_claims"]` are append-only within a run. Never mutate existing entries.
- **Max turns hard limit**: Supervisor enforces `max_supervisor_turns: int = 10` and each sub-agent enforces `max_agent_turns: int = 3`. Exceeding either terminates with `status: "max_turns_exceeded"`.
- **No infinite loops**: Every cycle MUST decrement a turn counter. Router checks this before re-entering any node.

### Agent Topology
```
Research Question
        │
        ▼
[Decomposer] ──► sub_queries[]
        │
   ┌────┴────────────────────────┐
   ▼                             ▼
[ArXiv Retriever]         [PubMed Retriever]   ← parallel fan-out per sub-query
        │                             │
        └──────────┬──────────────────┘
                   ▼
         [Citation Traverser]   ← optional multi-hop reference fetch
                   │
                   ▼
            [Extractor]         ← PaperClaim triples per paper
                   │
                   ▼
         [Conflict Detector]    ← pairwise comparison, credibility weighting
                   │
                   ▼
          [Guardrails Node]     ← fails? → back to Supervisor
                   │ passes
                   ▼
           [Synthesizer]        ← structured review + gap detection + citations
                   │
                   ▼
        [Output + RAG Memory]
```

### Memory Architecture
- **Short-term**: `state["messages"]` — capped at 20. When cap is hit, distill via `memory/short_term.py:distill_messages()`.
- **Long-term**: PostgreSQL + pgvector. Every completed run persists a summary embedding keyed by `(query_hash, run_id)`. Retrieved at session start to seed context.
- **RAG index**: Paper abstracts + full-text chunks stored in pgvector. Re-ranked by cosine similarity per sub-query.
- **Redis cache**: Tool results cached by `(tool_name, query_hash)` with 24h TTL.

---

## Code Standards

- **Python 3.11+** — use `match/case` for routing, `TypedDict` for state, `dataclass` for config.
- **Pydantic v2** for all API schemas. Use `model_validator` not `@validator`.
- **Async everywhere**: All LangGraph nodes must be `async def`. Parallel tool calls use `asyncio.gather()`.
- **Typed strictly**: Every function has full type annotations. `mypy --strict` must pass.
- **No bare `except:`** — always catch specific exceptions. Log with `structlog`, not `print()`.
- **Tool failures**: Return `ToolResult(success=False, error=str(e))` — never raise inside a node.
- **Structured output**: Claim extraction uses Claude tool use / structured output, not free-text parsing.

---

## Environment Variables

```bash
# Required
ANTHROPIC_API_KEY=
OPENAI_API_KEY=                          # Embeddings only (text-embedding-3-small)
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/lit_review
REDIS_URL=redis://localhost:6379/0

# Optional tuning
DECOMPOSER_MODEL=claude-opus-4-8
RETRIEVER_MODEL=claude-haiku-4-5-20251001
EXTRACTOR_MODEL=claude-haiku-4-5-20251001
CONFLICT_MODEL=claude-sonnet-4-6
SYNTHESIS_MODEL=claude-opus-4-8
GUARDRAILS_MODEL=claude-sonnet-4-6
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536
MAX_PAPERS_PER_QUERY=10
CITATION_HOP_DEPTH=1
MAX_SUPERVISOR_TURNS=10
MAX_SUBAGENT_TURNS=3
SHORT_TERM_MESSAGE_CAP=20
TOOL_CACHE_TTL_SECONDS=86400
```

---

## Key Implementation Notes

### State Schema (`src/graph/state.py`)
```python
class ReviewAgentState(TypedDict):
    # Inputs
    query: str
    domain: str
    max_papers: int
    retrieval_sources: list[str]
    enable_citation_traversal: bool

    # Plan
    sub_queries: list[str]                        # Set by DecomposerAgent, required before retrieval
    supervisor_turns: int
    agent_turns: dict[str, int]
    status: Literal["running", "completed", "failed", "max_turns_exceeded"]

    # Retrieval
    retrieved_papers: list[Paper]                 # Append-only
    paper_embeddings: dict[str, list[float]]

    # Extraction
    extracted_claims: list[PaperClaim]            # Append-only
    credibility_scores: dict[str, float]          # paper_id → score

    # Conflict analysis
    conflicts: list[ConflictReport]
    consensus_scores: dict[str, ConsensusLevel]   # claim_key → strong/contested/emerging
    research_gaps: list[str]

    # Guardrails
    guardrail_failures: int
    last_guardrail_result: GuardrailResult | None

    # Output
    messages: list[BaseMessage]
    final_review: str | None
    citations: list[Citation]
    run_metadata: RunMetadata
```

### PaperClaim Triple Schema
```python
@dataclass
class PaperClaim:
    paper_id: str
    subject: str            # e.g. "BERT"
    predicate: str          # e.g. "outperforms"
    object: str             # e.g. "GPT-2 on GLUE benchmark"
    confidence: float       # 0–1
    source_section: str     # "abstract" | "results" | "conclusion"
    raw_quote: str          # grounding quote from paper
```

### ConflictReport Schema
```python
@dataclass
class ConflictReport:
    claim_a: PaperClaim
    claim_b: PaperClaim
    conflict_type: Literal["methodology", "scope", "temporal", "dataset"]
    severity: float                 # 0–1
    credibility_weighted_score: float
    explanation: str
```

### Guardrails Rubric (`src/graph/guardrails.py`)
All four dimensions must score ≥ 0.7 to pass:
1. **retrieval_relevance** — retrieved papers address the sub-query?
2. **claim_extraction_fidelity** — claims grounded in paper text, not hallucinated?
3. **conflict_classification_accuracy** — flagged conflicts are real contradictions?
4. **coverage_completeness** — all sub-queries addressed?

After `guardrail_failures >= 2`, mark `status: "failed"` and exit.

### Model Selection Strategy
| Task | Model | Reason |
|------|-------|--------|
| Decomposition | `claude-opus-4-8` | Sets quality ceiling; nuanced query understanding |
| Retrieval routing | `claude-haiku-4-5-20251001` | Fast query → API param mapping |
| Claim extraction | `claude-haiku-4-5-20251001` | High volume structured JSON output |
| Guardrails reflection | `claude-sonnet-4-6` | Hallucination + fidelity nuance |
| Conflict detection | `claude-sonnet-4-6` | Cross-paper reasoning |
| Final synthesis | `claude-opus-4-8` | Multi-paper long-form reasoning |

---

## Development Phases

- [ ] Phase 1: State schema + graph skeleton + decomposer node
- [ ] Phase 2: ArXiv retriever + pgvector indexing + cosine re-ranking
- [ ] Phase 3: PubMed retriever + Semantic Scholar citation traversal
- [ ] Phase 4: Extractor agent + PaperClaim triple schema
- [ ] Phase 5: Conflict detector + credibility weighting + consensus scoring
- [ ] Phase 6: Guardrails reflection node + self-correction loop
- [ ] Phase 7: Synthesizer + research gap detection + citation engine
- [ ] Phase 8: Short/long-term memory sync (pgvector)
- [ ] Phase 9: FastAPI wrapper + async job queue
- [ ] Phase 10: Next.js review UI (conflict highlights + consensus badges)
- [ ] Phase 11: Evaluation suite + LLM-as-judge benchmarks
- [ ] Phase 12: Docker + observability (LangSmith tracing)

---

## Evaluation Targets

| Metric | Target | Measurement |
|--------|--------|-------------|
| Retrieval precision@10 | ≥ 80% | Human-labeled relevance vs retrieved set |
| Conflict recall | ≥ 75% | LLM judge vs hand-labeled conflict set |
| Review factual grounding | ≥ 85% | Citation coverage score |
| End-to-end latency (p95) | ≤ 90s | Async timing instrumentation |
| Token cost per review (30 papers) | ≤ $0.50 | `run_metadata.estimated_cost` |
| Max turn termination coverage | 100% | All runs exit cleanly |

---

## Reference Docs

- @docs/architecture.md — Full 5-section technical blueprint
- @docs/state_schema.md — Complete TypedDict + Pydantic model definitions
- @docs/agent_registry.md — Agent capabilities, tool bindings, and prompts
- @docs/evaluation_rubrics.md — LLM-as-judge scoring templates

---

## Anti-Patterns to Avoid

- Never retrieve papers before `state["sub_queries"]` is set — blind retrieval kills precision
- Never mutate `state["retrieved_papers"]` or `state["extracted_claims"]` — append only
- Never parse claim triples from free text — always use Claude structured output / tool use
- Never call LLM APIs outside of node functions — no top-level inference
- Never store API keys in state — use env vars via `config.py` only
- Never skip the guardrails node — all agent outputs route through it
- Never allow unbounded loops — always check turn counters
- Never use `time.sleep()` — use `asyncio.sleep()` exclusively
- Never catch bare `except:` — always catch specific exceptions and log via `structlog`
