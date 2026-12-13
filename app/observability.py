"""Langfuse v3/v4 (OpenTelemetry) observability helpers and auth/smoke-test utilities."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langfuse import Langfuse

load_dotenv()


def _langfuse_config() -> dict[str, str]:
    """Read Langfuse credentials and host from environment variables."""
    host = (
        os.getenv("LANGFUSE_HOST")
        or os.getenv("LANGFUSE_BASE_URL")
        or "https://cloud.langfuse.com"
    ).strip()
    return {
        "public_key": os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
        "secret_key": os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
        "host": host,
    }


def get_langfuse_client() -> Langfuse:
    """Create a configured Langfuse client."""
    cfg = _langfuse_config()
    if not cfg["public_key"] or not cfg["secret_key"]:
        raise ValueError(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set in .env"
        )
    os.environ.setdefault("LANGFUSE_HOST", cfg["host"])
    os.environ.setdefault("LANGFUSE_BASE_URL", cfg["host"])
    return Langfuse(
        public_key=cfg["public_key"],
        secret_key=cfg["secret_key"],
        host=cfg["host"],
    )


def langfuse_run_metadata(
    session_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build LangChain/LangGraph config metadata recognized by Langfuse v3/v4."""
    out: dict[str, Any] = dict(metadata or {})
    if session_id:
        out["langfuse_session_id"] = session_id
    if tags:
        out["langfuse_tags"] = tags
    return out


def create_langfuse_handler(
    session_id: str | None = None,
    trace_name: str = "analyze_run",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Create a LangChain/LangGraph CallbackHandler for Langfuse v3/v4 OTel tracing."""
    from langfuse.langchain import CallbackHandler

    cfg = _langfuse_config()
    if not cfg["public_key"] or not cfg["secret_key"]:
        raise ValueError(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set in .env"
        )
    os.environ["LANGFUSE_PUBLIC_KEY"] = cfg["public_key"]
    os.environ["LANGFUSE_SECRET_KEY"] = cfg["secret_key"]
    os.environ["LANGFUSE_HOST"] = cfg["host"]
    os.environ["LANGFUSE_BASE_URL"] = cfg["host"]
    return CallbackHandler(public_key=cfg["public_key"])


def check_langfuse_auth() -> bool:
    """Verify Langfuse credentials via auth_check()."""
    client = get_langfuse_client()
    return bool(client.auth_check())


def send_dummy_trace(name: str = "phase0_smoke_test") -> str:
    """Send a minimal dummy OTel trace to Langfuse and flush it."""
    client = get_langfuse_client()
    with client.start_as_current_observation(as_type="span", name=name) as span:
        span.update(metadata={"environment": os.getenv("APP_ENV", "dev")})
        trace_id = span.trace_id
    client.flush()
    return str(trace_id)


if __name__ == "__main__":
    ok = check_langfuse_auth()
    print(f"Langfuse auth_check: {ok}")
    if not ok:
        raise SystemExit(1)
    trace_id = send_dummy_trace()
    print(f"Dummy trace sent: {trace_id}")
