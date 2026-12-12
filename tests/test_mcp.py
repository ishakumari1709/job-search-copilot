"""Unit and integration tests for Phase 6 FastMCP server and MultiServerMCPClient."""

from pathlib import Path
from unittest.mock import patch

from app.graph import run_graph
from app.mcp_client import _parse_mcp_payload, fetch_jobs_via_mcp
from app.state import ResumeProfile, ToolError
from mcp_server import jobs_server


def test_search_jobs_direct_and_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(jobs_server, "CACHE_DIR", tmp_path)
    results = jobs_server.search_jobs(query="Python LangGraph", limit=3)
    assert len(results) == 3
    assert all(r["source"] == "mcp" for r in results)
    assert any("LangGraph" in r["title"] or "LangGraph" in r["description"] for r in results)

    cache_files = list(tmp_path.glob("mcp_*.json"))
    assert len(cache_files) == 1

    # Second call hits cache
    cached_results = jobs_server.search_jobs(query="Python LangGraph", limit=3)
    assert cached_results == results


def test_fetch_jobs_via_mcp_real_stdio() -> None:
    jobs = fetch_jobs_via_mcp(query="Python FastAPI", limit=2)
    assert not isinstance(jobs, ToolError), jobs
    assert len(jobs) == 2
    assert all(j["source"] == "mcp" for j in jobs)


def test_mcp_crash_and_malformed_return_tool_error() -> None:
    crashed = fetch_jobs_via_mcp(
        query="Python",
        server_args=["-c", "import sys; sys.exit(1)"],
    )
    assert isinstance(crashed, ToolError)
    assert crashed.tool_name == "search_jobs"

    try:
        _parse_mcp_payload("{not-valid-json")
        assert False, "Expected ValueError/JSONDecodeError"
    except ValueError:
        pass


def test_graph_falls_back_when_mcp_server_crashes(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp_crash.db"
    fake_profile = ResumeProfile(
        name="Ishak",
        skills=["Python", "FastAPI"],
        years_experience=3.0,
    )
    crash_err = ToolError(
        tool_name="search_jobs",
        error_type="RuntimeError",
        message="MCP server crashed",
    )

    with (
        patch("app.graph.parse_resume", return_value=fake_profile),
        patch("app.graph.fetch_jobs_from_source", return_value=crash_err),
    ):
        state = run_graph(
            resume_text="Ishak - Python FastAPI engineer",
            query="Python",
            thread_id="mcp-crash-thread",
            db_path=db_path,
        )

    assert state["attempts"] == 2
    assert state["path_taken"] == ["parse_resume", "fetch_jobs", "fetch_jobs", "fallback"]
    assert state["approved"] is False
    assert any("MCP server crashed" in e for e in state["errors"])
