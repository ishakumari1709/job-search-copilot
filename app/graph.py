"""LangGraph workflow, node wrappers, SQLite checkpointing, and CLI runner."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.observability import create_langfuse_handler
from app.state import GapAnalysis, GraphState, Job, ResumeProfile, ToolError
from app.tools import (
    draft_summary,
    parse_resume,
    retrieve_similar_jobs,
    score_match,
)

CHECKPOINTS_DB = Path(__file__).resolve().parent.parent / "checkpoints.db"
DEFAULT_RESUME_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_resume.txt"


def _append_path(state: GraphState, node_name: str) -> list[str]:
    return [*(state.get("path_taken") or []), node_name]


def _append_error(state: GraphState, msg: str) -> list[str]:
    return [*(state.get("errors") or []), msg]


def parse_resume_node(state: GraphState) -> dict[str, Any]:
    """Parse raw resume_text into a structured ResumeProfile."""
    path = _append_path(state, "parse_resume")
    try:
        res = parse_resume(state.get("resume_text", ""))
        if isinstance(res, ToolError):
            return {
                "profile": None,
                "errors": _append_error(state, f"parse_resume: {res.error_type}: {res.message}"),
                "path_taken": path,
            }
        return {"profile": res.model_dump(), "path_taken": path}
    except Exception as exc:
        return {
            "profile": None,
            "errors": _append_error(state, f"parse_resume: {type(exc).__name__}: {exc}"),
            "path_taken": path,
        }


def retrieve_similar_node(state: GraphState) -> dict[str, Any]:
    """Retrieve similar jobs from Qdrant and merge into state['jobs']."""
    path = _append_path(state, "retrieve_similar")
    existing = list(state.get("jobs") or [])
    try:
        query = (state.get("query") or "").strip()
        if not query and state.get("profile"):
            roles = state["profile"].get("roles") or []
            skills = state["profile"].get("skills") or []
            query = " ".join([*roles, *skills[:5]]).strip()
        res = retrieve_similar_jobs(query or "software engineer", top_k=3)
        if isinstance(res, ToolError):
            return {
                "jobs": existing,
                "errors": _append_error(state, f"retrieve_similar: {res.error_type}: {res.message}"),
                "path_taken": path,
            }
        seen_ids = {j.get("id") for j in existing}
        merged = [*existing, *(j.model_dump() for j in res if j.id not in seen_ids)]
        return {"jobs": merged, "path_taken": path}
    except Exception as exc:
        return {
            "jobs": existing,
            "errors": _append_error(state, f"retrieve_similar: {type(exc).__name__}: {exc}"),
            "path_taken": path,
        }


def score_node(state: GraphState) -> dict[str, Any]:
    """Score candidate profile against retrieved jobs."""
    path = _append_path(state, "score")
    profile_raw = state.get("profile")
    jobs_raw = state.get("jobs") or []
    if not profile_raw or not jobs_raw:
        return {"matches": [], "path_taken": path}

    errors = list(state.get("errors") or [])
    matches: list[dict[str, Any]] = []
    try:
        profile = ResumeProfile.model_validate(profile_raw)
        for job_dict in jobs_raw[:3]:
            job = Job.model_validate(job_dict)
            res = score_match(profile, job)
            if isinstance(res, ToolError):
                errors.append(f"score({job.id}): {res.error_type}: {res.message}")
                continue
            matches.append(res.model_dump())
        matches.sort(key=lambda m: float(m.get("score", 0.0)), reverse=True)
    except Exception as exc:
        errors.append(f"score: {type(exc).__name__}: {exc}")

    return {"matches": matches, "errors": errors, "path_taken": path}


def gap_analysis_node(state: GraphState) -> dict[str, Any]:
    """Compute rule-based skill gap analysis for the top-matched job."""
    path = _append_path(state, "gap_analysis")
    profile_raw = state.get("profile")
    matches = state.get("matches") or []
    jobs_raw = state.get("jobs") or []
    if not profile_raw or not matches or not jobs_raw:
        return {"gaps": None, "path_taken": path}

    try:
        top_job_id = matches[0]["job_id"]
        job_dict = next((j for j in jobs_raw if j.get("id") == top_job_id), jobs_raw[0])
        profile_skills = {s.lower(): s for s in (profile_raw.get("skills") or [])}
        job_skills = job_dict.get("skills") or []

        matched = [s for s in job_skills if s.lower() in profile_skills]
        missing = [s for s in job_skills if s.lower() not in profile_skills]
        notes = (
            f"Matched {len(matched)}/{len(job_skills)} listed skills for {job_dict.get('title', top_job_id)}."
            if job_skills
            else "No explicit skills listed on posting."
        )
        gap = GapAnalysis(
            job_id=top_job_id,
            matched_skills=matched,
            missing_skills=missing,
            notes=notes,
        )
        return {"gaps": gap.model_dump(), "path_taken": path}
    except Exception as exc:
        return {
            "gaps": None,
            "errors": _append_error(state, f"gap_analysis: {type(exc).__name__}: {exc}"),
            "path_taken": path,
        }


def draft_node(state: GraphState) -> dict[str, Any]:
    """Draft a tailored summary for the top-matched job."""
    path = _append_path(state, "draft_summary")
    profile_raw = state.get("profile")
    matches = state.get("matches") or []
    jobs_raw = state.get("jobs") or []
    if not profile_raw or not matches or not jobs_raw:
        return {"draft": None, "path_taken": path}

    try:
        profile = ResumeProfile.model_validate(profile_raw)
        top_job_id = matches[0]["job_id"]
        job_dict = next((j for j in jobs_raw if j.get("id") == top_job_id), jobs_raw[0])
        job = Job.model_validate(job_dict)
        gaps = GapAnalysis.model_validate(state["gaps"]) if state.get("gaps") else None
        res = draft_summary(
            profile=profile,
            job=job,
            gaps=gaps,
            resume_text=state.get("resume_text"),
        )
        if isinstance(res, ToolError):
            return {
                "draft": None,
                "errors": _append_error(state, f"draft: {res.error_type}: {res.message}"),
                "path_taken": path,
            }
        return {"draft": res.tailored_summary, "path_taken": path}
    except Exception as exc:
        return {
            "draft": None,
            "errors": _append_error(state, f"draft: {type(exc).__name__}: {exc}"),
            "path_taken": path,
        }


def get_sqlite_checkpointer(db_path: Path | str = CHECKPOINTS_DB) -> SqliteSaver:
    """Create a SqliteSaver backed by a local SQLite database file."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


def build_graph(checkpointer: Any | None = None) -> Any:
    """Build and compile the linear Phase 4 LangGraph workflow."""
    builder = StateGraph(GraphState)
    builder.add_node("parse_resume", parse_resume_node)
    builder.add_node("retrieve_similar", retrieve_similar_node)
    builder.add_node("score", score_node)
    builder.add_node("gap_analysis", gap_analysis_node)
    builder.add_node("draft_summary", draft_node)

    builder.add_edge(START, "parse_resume")
    builder.add_edge("parse_resume", "retrieve_similar")
    builder.add_edge("retrieve_similar", "score")
    builder.add_edge("score", "gap_analysis")
    builder.add_edge("gap_analysis", "draft_summary")
    builder.add_edge("draft_summary", END)

    return builder.compile(checkpointer=checkpointer)


def run_graph(
    resume_text: str,
    query: str,
    thread_id: str,
    location: str | None = None,
    db_path: Path | str = CHECKPOINTS_DB,
) -> GraphState:
    """Execute the graph end-to-end with SQLite checkpointing and Langfuse tracing."""
    checkpointer = get_sqlite_checkpointer(db_path)
    graph = build_graph(checkpointer=checkpointer)

    initial_state: GraphState = {
        "resume_text": resume_text,
        "query": query,
        "location": location,
        "profile": None,
        "jobs": [],
        "matches": [],
        "gaps": None,
        "draft": None,
        "approved": None,
        "errors": [],
        "attempts": 0,
        "provider_used": None,
        "path_taken": [],
    }

    callbacks = []
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        callbacks.append(
            create_langfuse_handler(
                session_id=thread_id,
                trace_name="analyze_run",
                tags=[os.getenv("APP_ENV", "dev")],
                metadata={"environment": os.getenv("APP_ENV", "dev")},
            )
        )

    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if callbacks:
        config["callbacks"] = callbacks

    result = graph.invoke(initial_state, config=config)
    for cb in callbacks:
        if hasattr(cb, "flush"):
            cb.flush()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Job-Search Copilot linear graph")
    parser.add_argument("--thread-id", default="cli-thread-1", help="Checkpoint thread id")
    parser.add_argument(
        "--resume-file",
        default=str(DEFAULT_RESUME_PATH),
        help="Path to resume text file",
    )
    parser.add_argument(
        "--query",
        default="Python LangGraph FastAPI AI engineer",
        help="Job search query",
    )
    args = parser.parse_args()

    resume_text = Path(args.resume_file).read_text(encoding="utf-8")
    final_state = run_graph(
        resume_text=resume_text,
        query=args.query,
        thread_id=args.thread_id,
    )
    print(json.dumps(final_state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
