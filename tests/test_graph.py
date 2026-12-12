"""Unit tests for Phase 5 branching LangGraph, retries, fallback, and interrupt/resume."""

from pathlib import Path
from unittest.mock import patch

from app.graph import (
    build_graph,
    get_sqlite_checkpointer,
    resume_approval,
    run_graph,
)
from app.state import DraftSummary, Job, MatchScore, ResumeProfile, ToolError


def _fake_profile() -> ResumeProfile:
    return ResumeProfile(
        name="Ishak",
        skills=["Python", "FastAPI", "LangGraph"],
        years_experience=3.0,
        roles=["AI Engineer"],
        projects=["Job-Search Copilot"],
        raw_text_hash="abc",
    )


def _fake_job() -> Job:
    return Job(
        id="job-001",
        title="AI / LangGraph Engineer",
        company="VectorPulse",
        skills=["Python", "LangGraph", "Docker"],
        description="Build LangGraph agents",
        source="index",
    )


def test_happy_path_interrupts_and_resumes_approve_and_reject(tmp_path: Path) -> None:
    db_path = tmp_path / "test_checkpoints.db"
    fake_profile = _fake_profile()
    fake_job = _fake_job()
    fake_score = MatchScore(
        job_id="job-001",
        score=85.0,
        matched_skills=["Python", "LangGraph"],
        missing_skills=["Docker"],
        reasoning="Strong Python and LangGraph match.",
    )
    fake_draft = DraftSummary(
        job_id="job-001",
        tailored_summary="Ishak has 3 years of Python and LangGraph experience.",
        highlighted_skills=["Python", "LangGraph"],
    )

    with (
        patch("app.graph.parse_resume", return_value=fake_profile),
        patch("app.graph.fetch_jobs_from_source", return_value=[fake_job.model_dump()]),
        patch("app.graph.retrieve_similar_jobs", return_value=[fake_job]),
        patch("app.graph.score_match", return_value=fake_score),
        patch("app.graph.draft_summary", return_value=fake_draft),
    ):
        paused = run_graph(
            resume_text="Ishak - Python FastAPI LangGraph engineer",
            query="LangGraph engineer",
            thread_id="approve-thread",
            db_path=db_path,
        )
        assert "__interrupt__" in paused
        assert paused["draft"] == fake_draft.tailored_summary

        resumed = resume_approval("approve-thread", approved=True, db_path=db_path)
        assert resumed["approved"] is True
        assert resumed["draft"] == fake_draft.tailored_summary
        assert resumed["path_taken"] == [
            "parse_resume",
            "fetch_jobs",
            "retrieve_similar",
            "score",
            "gap_analysis",
            "draft_summary",
            "human_approval",
        ]

        # Test rejection path on a separate thread
        paused_rej = run_graph(
            resume_text="Ishak - Python FastAPI LangGraph engineer",
            query="LangGraph engineer",
            thread_id="reject-thread",
            db_path=db_path,
        )
        assert "__interrupt__" in paused_rej
        rejected = resume_approval("reject-thread", approved=False, db_path=db_path)
        assert rejected["approved"] is False
        assert "rejected" in rejected["draft"].lower()


def test_empty_resume_falls_back_immediately(tmp_path: Path) -> None:
    db_path = tmp_path / "fallback_parse.db"
    err = ToolError(
        tool_name="parse_resume",
        error_type="ValidationError",
        message="resume_text too short",
    )
    with patch("app.graph.parse_resume", return_value=err):
        state = run_graph(
            resume_text="",
            query="Python",
            thread_id="bad-resume-thread",
            db_path=db_path,
        )

    assert state["path_taken"] == ["parse_resume", "fallback"]
    assert state["approved"] is False
    assert "fallback" in state["draft"].lower()


def test_empty_jobs_retries_twice_then_falls_back(tmp_path: Path) -> None:
    db_path = tmp_path / "retry_fetch.db"
    with (
        patch("app.graph.parse_resume", return_value=_fake_profile()),
        patch("app.graph.fetch_jobs_from_source", return_value=[]) as mock_fetch,
    ):
        state = run_graph(
            resume_text="Ishak - Python FastAPI LangGraph engineer",
            query="nonexistent-role",
            thread_id="retry-thread",
            db_path=db_path,
        )

    assert mock_fetch.call_count == 2
    assert state["attempts"] == 2
    assert state["path_taken"] == ["parse_resume", "fetch_jobs", "fetch_jobs", "fallback"]
    assert state["approved"] is False
    assert "fallback" in state["draft"].lower()

    cp = get_sqlite_checkpointer(db_path)
    saved = build_graph(checkpointer=cp).get_state({"configurable": {"thread_id": "retry-thread"}})
    assert saved.values["attempts"] == 2
