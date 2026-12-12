"""Unit tests for Phase 3 typed tools, repair retry, ToolError, and groundedness."""

from unittest.mock import patch

from pydantic import ValidationError

from app.state import (
    DraftSummary,
    GapAnalysis,
    Job,
    MatchScore,
    ResumeProfile,
    ToolError,
)
from app.tools import (
    draft_summary,
    find_ungrounded_skills,
    parse_resume,
    retrieve_similar_jobs,
    score_match,
)


def test_bad_inputs_return_tool_error() -> None:
    err1 = parse_resume("too short")
    assert isinstance(err1, ToolError)
    assert err1.tool_name == "parse_resume"
    assert err1.error_type == "ValidationError"

    err2 = retrieve_similar_jobs("", top_k=5)
    assert isinstance(err2, ToolError)
    assert err2.tool_name == "retrieve_similar_jobs"

    err3 = retrieve_similar_jobs("python", top_k=99)
    assert isinstance(err3, ToolError)
    assert err3.error_type == "ValidationError"


def test_repair_retry_recovers_from_validation_error() -> None:
    resume = "Ishak Sharma - 3 years Python, FastAPI, Docker, and LangGraph experience."
    calls = {"n": 0}

    def _fake_invoke(*args, **kwargs) -> ResumeProfile:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("Malformed JSON on first attempt")
        return ResumeProfile(
            name="Ishak Sharma",
            skills=["Python", "FastAPI", "Kubernetes"],  # Kubernetes is ungrounded!
            years_experience=3,
            roles=["Backend Engineer"],
            projects=[],
        )

    with patch("app.tools.invoke_llm", side_effect=_fake_invoke):
        res = parse_resume(resume)

    assert calls["n"] == 2
    assert isinstance(res, ResumeProfile)
    assert res.skills == ["Python", "FastAPI"]
    assert find_ungrounded_skills(res.skills, resume) == []
    assert len(res.raw_text_hash) == 64


def test_double_failure_returns_tool_error() -> None:
    resume = "Ishak Sharma - 3 years Python, FastAPI, Docker, and LangGraph experience."
    with patch("app.tools.invoke_llm", side_effect=ValueError("bad json")):
        res = parse_resume(resume)
    assert isinstance(res, ToolError)
    assert res.tool_name == "parse_resume"


def test_score_match_and_draft_summary_groundedness() -> None:
    resume = "Built Python and FastAPI services with Qdrant and Docker."
    profile = ResumeProfile(
        name="Ishak",
        skills=["Python", "FastAPI", "Qdrant", "Docker"],
        years_experience=3,
    )
    job = Job(
        id="job-001",
        title="AI Engineer",
        company="VectorPulse",
        skills=["Python", "FastAPI", "Kubernetes"],
        description="Build AI services",
    )

    with patch(
        "app.tools.invoke_llm",
        return_value=MatchScore(
            job_id="wrong-id",
            score=82,
            matched_skills=["Python", "FastAPI"],
            missing_skills=["Kubernetes"],
            reasoning="Strong Python/FastAPI fit; missing Kubernetes.",
        ),
    ):
        score = score_match(profile, job)
    assert isinstance(score, MatchScore)
    assert score.job_id == "job-001"
    assert score.score == 82

    gaps = GapAnalysis(
        job_id="job-001",
        matched_skills=["Python", "FastAPI"],
        missing_skills=["Kubernetes"],
    )
    with patch(
        "app.tools.invoke_llm",
        return_value=DraftSummary(
            job_id="job-001",
            tailored_summary="Experienced in Python and FastAPI.",
            highlighted_skills=["Python", "FastAPI", "Kubernetes"],  # Kubernetes ungrounded
        ),
    ):
        draft = draft_summary(profile, job, gaps=gaps, resume_text=resume)
    assert isinstance(draft, DraftSummary)
    assert draft.highlighted_skills == ["Python", "FastAPI"]
    assert find_ungrounded_skills(draft.highlighted_skills, resume) == []


def test_retrieve_similar_jobs_returns_typed_jobs() -> None:
    fake_hit = {
        "id": "job-001",
        "title": "AI Engineer",
        "company": "VectorPulse",
        "location": "Bengaluru",
        "url": "https://example.com/1",
        "description": "LangGraph + Qdrant",
        "skills": ["Python", "LangGraph"],
        "source": "index",
        "score": 0.85,
    }
    with patch("app.tools.similar_jobs", return_value=[fake_hit]):
        jobs = retrieve_similar_jobs("Python LangGraph", top_k=1)
    assert isinstance(jobs, list)
    assert len(jobs) == 1
    assert isinstance(jobs[0], Job)
    assert jobs[0].id == "job-001"
