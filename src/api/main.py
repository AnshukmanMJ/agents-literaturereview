from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.health import router as health_router
from src.api.routes.review import router as review_router
from src.api.routes.sessions import router as sessions_router

log = structlog.get_logger(__name__)

_DEFAULT_ORIGINS = [
    "http://localhost:3000",
    "https://lit-review-agent-ui.vercel.app",
]
_raw_origins = os.environ.get("CORS_ORIGINS", "")
_CORS_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()] or _DEFAULT_ORIGINS


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    log.info("api.startup")
    yield
    log.info("api.shutdown")


app = FastAPI(
    title="Literature Review Agent API",
    description="Multi-agent system for scientific literature review with RAG and conflict detection",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(review_router)
app.include_router(sessions_router)


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {"status": "ok", "docs": "/docs", "health": "/health"}
