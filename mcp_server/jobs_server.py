"""FastMCP server exposing search_jobs(query, limit, location) with response caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_JOBS_PATH = ROOT_DIR / "data" / "sample_jobs.json"
CACHE_DIR = ROOT_DIR / "data" / "cache"

mcp = FastMCP("jobs-server")


def _load_jobs() -> list[dict[str, Any]]:
    return json.loads(SAMPLE_JOBS_PATH.read_text(encoding="utf-8"))


def _cache_path(query: str, limit: int, location: str) -> Path:
    payload = json.dumps(
        {"query": query.strip().lower(), "limit": limit, "location": location.strip().lower()},
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"mcp_{digest}.json"


@mcp.tool()
def search_jobs(
    query: str,
    limit: int = 5,
    location: str = "",
) -> list[dict[str, Any]]:
    """Search available job postings matching query and optional location."""
    clamped_limit = max(1, min(int(limit), 20))
    cache_file = _cache_path(query, clamped_limit, location)
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    tokens = [t.lower() for t in query.split() if len(t) > 1]
    loc_lower = location.strip().lower()
    jobs = _load_jobs()

    scored: list[tuple[int, dict[str, Any]]] = []
    for job in jobs:
        if loc_lower and loc_lower not in str(job.get("location", "")).lower():
            continue
        haystack = " ".join(
            [
                str(job.get("title", "")),
                str(job.get("description", "")),
                " ".join(job.get("skills") or []),
                str(job.get("location", "")),
            ]
        ).lower()
        hits = sum(1 for tok in tokens if tok in haystack)
        if hits > 0 or not tokens:
            scored.append((hits, {**job, "source": "mcp"}))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = [item for _, item in scored[:clamped_limit]]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    mcp.run(transport="stdio")
