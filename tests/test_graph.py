"""Unit tests for Phase 4 linear LangGraph workflow and SQLite checkpointing."""

from pathlib import Path
from unittest.mock import patch

from app.graph import build_graph, get_sqlite_checkpointer, run_graph
from app.state import DraftSummary, Job, MatchScore, ResumeProfile


def test_linear_graph_persists_checkpoint_and_state_keys(tmp_path: Path) -> None:
    db_path = tmp_path / "test_checkpoints.db"

    fake_profile = ResumeProfile(
        name="Ishak",
        skills=["Python", "FastAPI", "LangGraph"],
        years_experience=3.0,
        roles=["AI Engineer"],
        projects=["Job-Search Copilot"],
        raw_text_hash="abc",
    )
    fake_jobs = [
        Job(
            id="job-001",
            title="AI / LangGraph Engineer",
            company="VectorPulse",
            skills=["Python", "LangGraph", "Docker"],
            description="Build LangGraph agents",
            source="index",
        )
    ]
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
        patch("app.graph.retrieve_similar_jobs", return_value=fake_jobs),
        patch("app.graph.score_match", return_value=fake_score),
        patch("app.graph.draft_summary", return_value=fake_draft),
    ):
        state = run_graph(
            resume_text="Ishak - Python FastAPI LangGraph engineer",
            query="LangGraph engineer",
            thread_id="unit-thread-1",
            db_path=db_path,
        )

    for key in ("profile", "jobs", "matches", "gaps", "draft", "errors", "path_taken"):
        assert key in state
    assert state["path_taken"] == [
        "parse_resume",
        "retrieve_similar",
        "score",
        "gap_analysis",
        "draft_summary",
    ]
    assert state["gaps"]["missing_skills"] == ["Docker"]
    assert "Python" in state["draft"]
    assert db_path.exists()

    # Verify checkpoint is stored for thread_id
    cp = get_sqlite_checkpointer(db_path)
    graph = build_graph(checkpointer=cp)
    saved = graph.get_state({"configurable": {"thread_id": "unit-thread-1"}})
    assert saved.values["draft"] == fake_draft.tailored_summary
