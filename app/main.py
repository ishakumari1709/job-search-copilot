"""FastAPI HTTP wrapper for Job-Search Copilot (/health, /analyze, /approve)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.graph import (
    CHECKPOINTS_DB,
    build_graph,
    get_sqlite_checkpointer,
    resume_approval,
    run_graph,
)
from app.retrieval import DEFAULT_COLLECTION, get_qdrant_client, index_jobs


def ensure_qdrant_indexed() -> None:
    """Index sample_jobs.json into Qdrant if QDRANT_URL is set and collection is missing."""
    if not os.getenv("QDRANT_URL", "").strip():
        return
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_COLLECTION):
        index_jobs(client=client, collection_name=DEFAULT_COLLECTION)


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_qdrant_indexed()
    yield


app = FastAPI(
    title="Job-Search Copilot API",
    version="0.10.0",
    description="LangGraph + MCP + Qdrant + Langfuse job-search analysis API with human-in-the-loop approval.",
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: str = "ok"


class AnalyzeRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    resume_text: str = Field(min_length=20, max_length=30000)
    query: str = Field(min_length=2, max_length=500)
    location: str | None = Field(default=None, max_length=120)


class AnalyzeResponse(BaseModel):
    thread_id: str
    status: Literal["awaiting_approval", "completed", "failed"]
    top_matches: list[dict[str, Any]] = Field(default_factory=list)
    gaps: dict[str, Any] | None = None
    draft: str | None = None
    errors: list[str] = Field(default_factory=list)


class ApproveRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    approved: bool


class ApproveResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "rejected"]
    final_draft: str


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    """Run the job-search graph until human_approval interrupt or fallback."""
    state = run_graph(
        resume_text=req.resume_text,
        query=req.query,
        thread_id=req.thread_id,
        location=req.location,
        db_path=CHECKPOINTS_DB,
    )

    path = state.get("path_taken") or []
    if "__interrupt__" in state:
        status: Literal["awaiting_approval", "completed", "failed"] = "awaiting_approval"
    elif "fallback" in path:
        status = "failed"
    else:
        status = "completed"

    return AnalyzeResponse(
        thread_id=req.thread_id,
        status=status,
        top_matches=list(state.get("matches") or []),
        gaps=state.get("gaps"),
        draft=state.get("draft"),
        errors=list(state.get("errors") or []),
    )


@app.post("/approve", response_model=ApproveResponse)
def approve(req: ApproveRequest) -> ApproveResponse:
    """Resume a paused run at human_approval with approved=True or False."""
    cp = get_sqlite_checkpointer(CHECKPOINTS_DB)
    graph = build_graph(checkpointer=cp)
    snapshot = graph.get_state({"configurable": {"thread_id": req.thread_id}})
    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=404,
            detail=f"No run found for thread_id '{req.thread_id}'",
        )
    if "human_approval" not in (snapshot.next or ()):
        raise HTTPException(
            status_code=409,
            detail=f"Thread '{req.thread_id}' is not awaiting approval (next={snapshot.next})",
        )

    final_state = resume_approval(
        thread_id=req.thread_id,
        approved=req.approved,
        db_path=CHECKPOINTS_DB,
    )
    status: Literal["completed", "rejected"] = (
        "completed" if final_state.get("approved") else "rejected"
    )
    return ApproveResponse(
        thread_id=req.thread_id,
        status=status,
        final_draft=str(final_state.get("draft") or ""),
    )
