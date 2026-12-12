"""Pydantic data models, tool I/O schemas, and LangGraph state definition."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


class ToolError(BaseModel):
    """Structured error returned by tools on validation, timeout, or runtime failure."""

    tool_name: str
    error_type: str
    message: str


class ResumeProfile(BaseModel):
    """Structured candidate profile extracted from a resume."""

    name: str | None = None
    skills: list[str] = Field(default_factory=list)
    years_experience: float = Field(default=0.0, ge=0.0)
    roles: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    raw_text_hash: str = ""


class Job(BaseModel):
    """Normalized job posting from MCP search or Qdrant vector index."""

    id: str
    title: str
    company: str
    location: str = ""
    url: str = ""
    description: str = ""
    skills: list[str] = Field(default_factory=list)
    source: Literal["mcp", "index"] = "index"
    score: float | None = None


class MatchScore(BaseModel):
    """Match evaluation of a candidate profile against a single job posting."""

    job_id: str
    score: float = Field(ge=0.0, le=100.0)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    reasoning: str = ""


class GapAnalysis(BaseModel):
    """Rule-based + optional LLM skill gap summary for the top matched job."""

    job_id: str
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    notes: str = ""


class DraftSummary(BaseModel):
    """Tailored application summary grounded in the candidate's resume."""

    job_id: str
    tailored_summary: str
    highlighted_skills: list[str] = Field(default_factory=list)


# --- Tool Input Schemas ---


class ParseResumeInput(BaseModel):
    resume_text: str = Field(min_length=20, max_length=30000)

    @field_validator("resume_text")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped) < 20:
            raise ValueError("resume_text must contain at least 20 non-whitespace characters")
        return stripped


class RetrieveSimilarJobsInput(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class ScoreMatchInput(BaseModel):
    profile: ResumeProfile
    job: Job


class DraftSummaryInput(BaseModel):
    profile: ResumeProfile
    job: Job
    gaps: GapAnalysis | None = None


# --- LangGraph State ---


class GraphState(TypedDict, total=False):
    resume_text: str
    query: str
    location: str | None
    profile: dict[str, Any] | None
    jobs: list[dict[str, Any]]
    matches: list[dict[str, Any]]
    gaps: dict[str, Any] | None
    draft: str | None
    approved: bool | None
    errors: list[str]
    attempts: int
    provider_used: str | None
    path_taken: list[str]
