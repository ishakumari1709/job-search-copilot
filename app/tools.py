"""Typed tools with Pydantic validation, one-repair-retry, timeouts, and groundedness checks."""

from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.llm import invoke_llm
from app.retrieval import similar_jobs
from app.state import (
    DraftSummary,
    DraftSummaryInput,
    GapAnalysis,
    Job,
    MatchScore,
    ParseResumeInput,
    ResumeProfile,
    RetrieveSimilarJobsInput,
    ScoreMatchInput,
    ToolError,
)

T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_TOOL_TIMEOUT = 30.0


def load_prompt(prompt_name: str) -> tuple[str, str]:
    """Load a versioned prompt template from prompts/<prompt_name>.txt."""
    path = PROMPTS_DIR / f"{prompt_name}.txt"
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    version = prompt_name
    body = text
    if lines and lines[0].startswith("VERSION:"):
        version = lines[0].split(":", 1)[1].strip()
        body = "\n".join(lines[1:]).lstrip()
    return version, body


def _normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for groundedness matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def find_ungrounded_skills(skills: list[str], resume_text: str) -> list[str]:
    """Return skills that do not appear in resume_text (case-insensitive)."""
    norm_resume = _normalize_text(resume_text)
    ungrounded: list[str] = []
    for skill in skills:
        norm_skill = _normalize_text(skill)
        if not norm_skill:
            continue
        if norm_skill not in norm_resume:
            ungrounded.append(skill)
    return ungrounded


def filter_grounded_skills(skills: list[str], resume_text: str) -> list[str]:
    """Keep only skills that appear in resume_text."""
    norm_resume = _normalize_text(resume_text)
    return [s for s in skills if _normalize_text(s) and _normalize_text(s) in norm_resume]


def _run_structured_with_repair(
    prompt: str,
    schema: type[T],
    tool_name: str,
    timeout: float = DEFAULT_TOOL_TIMEOUT,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> T | ToolError:
    """Invoke structured LLM output with one repair retry on schema/JSON failure."""
    meta = {"tool": tool_name, "environment": os.getenv("APP_ENV", "dev"), **(metadata or {})}
    try:
        return invoke_llm(
            prompt,
            schema=schema,
            timeout=timeout,
            session_id=session_id,
            trace_name=f"tool:{tool_name}",
            tags=["tool", tool_name],
            metadata=meta,
        )
    except (ValidationError, ValueError) as first_err:
        repair_prompt = (
            f"{prompt}\n\n"
            f"PREVIOUS OUTPUT FAILED VALIDATION WITH ERROR:\n{first_err}\n"
            "Fix the JSON so it strictly matches the schema. Return ONLY valid JSON."
        )
        try:
            return invoke_llm(
                repair_prompt,
                schema=schema,
                timeout=timeout,
                use_cache=False,
                session_id=session_id,
                trace_name=f"tool:{tool_name}:repair",
                tags=["tool", tool_name, "repair"],
                metadata={**meta, "repair": True},
            )
        except Exception as repair_err:
            return ToolError(
                tool_name=tool_name,
                error_type=type(repair_err).__name__,
                message=str(repair_err),
            )
    except Exception as exc:
        return ToolError(
            tool_name=tool_name,
            error_type=type(exc).__name__,
            message=str(exc),
        )


def parse_resume(
    resume_text: str,
    timeout: float = DEFAULT_TOOL_TIMEOUT,
    session_id: str | None = None,
    prompt_name: str = "parse_v1",
) -> ResumeProfile | ToolError:
    """Parse raw resume text into a grounded ResumeProfile or ToolError."""
    try:
        validated = ParseResumeInput(resume_text=resume_text)
    except ValidationError as exc:
        return ToolError(
            tool_name="parse_resume",
            error_type="ValidationError",
            message=str(exc),
        )

    version, template = load_prompt(prompt_name)
    prompt = template.format(resume_text=validated.resume_text)
    result = _run_structured_with_repair(
        prompt=prompt,
        schema=ResumeProfile,
        tool_name="parse_resume",
        timeout=timeout,
        session_id=session_id,
        metadata={"prompt_version": version},
    )
    if isinstance(result, ToolError):
        return result

    result.raw_text_hash = hashlib.sha256(
        validated.resume_text.encode("utf-8")
    ).hexdigest()
    result.skills = filter_grounded_skills(result.skills, validated.resume_text)
    return result


def retrieve_similar_jobs(
    query: str,
    top_k: int = 5,
    timeout: float = DEFAULT_TOOL_TIMEOUT,
    trace_id: str | None = None,
    rerank: bool = False,
) -> list[Job] | ToolError:
    """Retrieve similar jobs from Qdrant with input validation and timeout."""
    try:
        validated = RetrieveSimilarJobsInput(query=query, top_k=top_k)
    except ValidationError as exc:
        return ToolError(
            tool_name="retrieve_similar_jobs",
            error_type="ValidationError",
            message=str(exc),
        )

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                similar_jobs,
                validated.query,
                validated.top_k,
                None,
                "jobs",
                None,
                trace_id,
                rerank,
            )
            raw_hits = future.result(timeout=timeout)
        return [Job.model_validate(hit) for hit in raw_hits]
    except FuturesTimeoutError:
        return ToolError(
            tool_name="retrieve_similar_jobs",
            error_type="TimeoutError",
            message=f"Qdrant retrieval timed out after {timeout}s",
        )
    except Exception as exc:
        return ToolError(
            tool_name="retrieve_similar_jobs",
            error_type=type(exc).__name__,
            message=str(exc),
        )


def score_match(
    profile: ResumeProfile,
    job: Job,
    timeout: float = DEFAULT_TOOL_TIMEOUT,
    session_id: str | None = None,
    prompt_name: str = "score_v1",
) -> MatchScore | ToolError:
    """Score how well a candidate profile matches a job posting."""
    try:
        validated = ScoreMatchInput(profile=profile, job=job)
    except ValidationError as exc:
        return ToolError(
            tool_name="score_match",
            error_type="ValidationError",
            message=str(exc),
        )

    version, template = load_prompt(prompt_name)
    prompt = template.format(
        profile_json=validated.profile.model_dump_json(indent=2),
        job_json=validated.job.model_dump_json(indent=2),
    )
    result = _run_structured_with_repair(
        prompt=prompt,
        schema=MatchScore,
        tool_name="score_match",
        timeout=timeout,
        session_id=session_id,
        metadata={"prompt_version": version, "job_id": validated.job.id},
    )
    if isinstance(result, ToolError):
        return result
    result.job_id = validated.job.id
    return result


def draft_summary(
    profile: ResumeProfile,
    job: Job,
    gaps: GapAnalysis | None = None,
    resume_text: str | None = None,
    timeout: float = DEFAULT_TOOL_TIMEOUT,
    session_id: str | None = None,
    prompt_name: str = "draft_v1",
) -> DraftSummary | ToolError:
    """Draft a tailored, resume-grounded application summary."""
    try:
        validated = DraftSummaryInput(profile=profile, job=job, gaps=gaps)
    except ValidationError as exc:
        return ToolError(
            tool_name="draft_summary",
            error_type="ValidationError",
            message=str(exc),
        )

    version, template = load_prompt(prompt_name)
    gaps_payload = (
        validated.gaps.model_dump_json(indent=2)
        if validated.gaps
        else "{}"
    )
    prompt = template.format(
        profile_json=validated.profile.model_dump_json(indent=2),
        job_json=validated.job.model_dump_json(indent=2),
        gaps_json=gaps_payload,
    )
    result = _run_structured_with_repair(
        prompt=prompt,
        schema=DraftSummary,
        tool_name="draft_summary",
        timeout=timeout,
        session_id=session_id,
        metadata={"prompt_version": version, "job_id": validated.job.id},
    )
    if isinstance(result, ToolError):
        return result

    result.job_id = validated.job.id
    grounding_source = resume_text if resume_text else " ".join(validated.profile.skills)
    result.highlighted_skills = filter_grounded_skills(
        result.highlighted_skills, grounding_source
    )
    return result
