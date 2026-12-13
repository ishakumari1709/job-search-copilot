"""Unit and integration tests for Phase 7 FastAPI endpoints."""

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main as api_main
from app.state import DraftSummary, Job, MatchScore, ResumeProfile

client = TestClient(api_main.app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ensure_qdrant_indexed_when_url_set(monkeypatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    with (
        patch("app.main.get_qdrant_client") as mock_get,
        patch("app.main.index_jobs") as mock_index,
    ):
        mock_get.return_value.collection_exists.return_value = False
        api_main.ensure_qdrant_indexed()
        mock_index.assert_called_once()


def test_invalid_payloads_return_4xx() -> None:
    # Too short resume_text
    r1 = client.post(
        "/analyze",
        json={"thread_id": "t1", "resume_text": "short", "query": "python"},
    )
    assert r1.status_code == 422

    # Oversized query (> 500 chars)
    r2 = client.post(
        "/analyze",
        json={
            "thread_id": "t1",
            "resume_text": "A" * 50,
            "query": "x" * 501,
        },
    )
    assert r2.status_code == 422

    # Non-existent thread_id on /approve
    r3 = client.post("/approve", json={"thread_id": "missing-thread-xyz", "approved": True})
    assert r3.status_code == 404


def test_analyze_and_approve_flow(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "api_checkpoints.db"
    monkeypatch.setattr(api_main, "CHECKPOINTS_DB", db_path)

    fake_profile = ResumeProfile(
        name="Ishak",
        skills=["Python", "FastAPI", "LangGraph"],
        years_experience=3.0,
    )
    fake_job = Job(
        id="job-001",
        title="AI / LangGraph Engineer",
        company="VectorPulse",
        skills=["Python", "LangGraph", "Docker"],
        description="Build LangGraph agents",
        source="mcp",
    )
    fake_score = MatchScore(
        job_id="job-001",
        score=88.0,
        matched_skills=["Python", "LangGraph"],
        missing_skills=["Docker"],
        reasoning="Strong fit.",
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
        r_analyze = client.post(
            "/analyze",
            json={
                "thread_id": "api-thread-1",
                "resume_text": "Ishak - 3 years Python, FastAPI, LangGraph engineer.",
                "query": "Python LangGraph",
            },
        )
        assert r_analyze.status_code == 200
        body = r_analyze.json()
        assert body["status"] == "awaiting_approval"
        assert body["top_matches"][0]["job_id"] == "job-001"
        assert body["gaps"]["missing_skills"] == ["Docker"]

        r_approve = client.post(
            "/approve",
            json={"thread_id": "api-thread-1", "approved": True},
        )
        assert r_approve.status_code == 200
        app_body = r_approve.json()
        assert app_body["status"] == "completed"
        assert "Python" in app_body["final_draft"]
