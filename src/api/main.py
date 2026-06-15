from __future__ import annotations

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.health import router as health_router
from src.api.routes.review import router as review_router
from src.api.routes.sessions import router as sessions_router

log = structlog.get_logger(__name__)

app = FastAPI(
    title="Literature Review Agent API",
    description="Multi-agent system for scientific literature review with RAG and conflict detection",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(review_router)
app.include_router(sessions_router)


@app.on_event("startup")
async def startup() -> None:
    log.info("api.startup")


@app.on_event("shutdown")
async def shutdown() -> None:
    log.info("api.shutdown")
