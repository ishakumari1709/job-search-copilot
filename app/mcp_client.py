"""MCP client helper using MultiServerMCPClient with timeout and crash handling."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import ValidationError

from app.state import Job, ToolError

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MCP_TIMEOUT = 15.0


def _parse_mcp_payload(raw: Any) -> list[dict[str, Any]]:
    """Normalize FastMCP / MultiServerMCPClient tool output into a list of job dicts."""
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return parsed
        raise ValueError(f"Expected list or dict JSON from MCP tool, got {type(parsed).__name__}")

    if isinstance(raw, list):
        items: list[dict[str, Any]] = []
        for elem in raw:
            if isinstance(elem, dict) and "text" in elem and isinstance(elem["text"], str):
                sub = json.loads(elem["text"])
                if isinstance(sub, list):
                    items.extend(sub)
                elif isinstance(sub, dict):
                    items.append(sub)
            elif isinstance(elem, dict):
                items.append(elem)
            elif isinstance(elem, str):
                sub = json.loads(elem)
                if isinstance(sub, list):
                    items.extend(sub)
                elif isinstance(sub, dict):
                    items.append(sub)
            else:
                raise ValueError(f"Unexpected element type in MCP output: {type(elem).__name__}")
        return items

    raise ValueError(f"Unexpected MCP tool output type: {type(raw).__name__}")


async def _call_search_jobs_async(
    query: str,
    limit: int = 5,
    location: str = "",
    server_args: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Connect to the FastMCP jobs server over stdio and invoke search_jobs."""
    client = MultiServerMCPClient(
        {
            "jobs": {
                "command": sys.executable,
                "args": server_args or ["-m", "mcp_server.jobs_server"],
                "transport": "stdio",
                "cwd": str(ROOT_DIR),
            }
        }
    )
    tools = await client.get_tools()
    search_tool = next((t for t in tools if t.name == "search_jobs"), None)
    if search_tool is None:
        raise RuntimeError("search_jobs tool not exposed by MCP server")

    raw = await search_tool.ainvoke(
        {"query": query, "limit": limit, "location": location}
    )
    items = _parse_mcp_payload(raw)
    validated = [Job.model_validate({**item, "source": "mcp"}).model_dump() for item in items]
    return validated


def fetch_jobs_via_mcp(
    query: str,
    location: str | None = None,
    limit: int = 5,
    timeout: float = DEFAULT_MCP_TIMEOUT,
    server_args: list[str] | None = None,
) -> list[dict[str, Any]] | ToolError:
    """Invoke MCP search_jobs synchronously with timeout, crash, and schema guards."""

    async def _run() -> list[dict[str, Any]]:
        return await asyncio.wait_for(
            _call_search_jobs_async(
                query=query,
                limit=limit,
                location=location or "",
                server_args=server_args,
            ),
            timeout=timeout,
        )

    try:
        return asyncio.run(_run())
    except asyncio.TimeoutError:
        return ToolError(
            tool_name="search_jobs",
            error_type="TimeoutError",
            message=f"MCP search_jobs timed out after {timeout}s",
        )
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        return ToolError(
            tool_name="search_jobs",
            error_type=type(exc).__name__,
            message=f"Malformed MCP response: {exc}",
        )
    except Exception as exc:
        return ToolError(
            tool_name="search_jobs",
            error_type=type(exc).__name__,
            message=f"MCP server failure: {exc}",
        )
