"""Langfuse observability helpers and auth/smoke-test utilities."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langfuse import Langfuse

load_dotenv()


def _langfuse_config() -> dict[str, str]:
    """Read Langfuse credentials and host from environment variables."""
    return {
        "public_key": os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
        "secret_key": os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
        "host": os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").strip(),
    }


def get_langfuse_client() -> Langfuse:
    """Create a configured Langfuse client."""
    cfg = _langfuse_config()
    if not cfg["public_key"] or not cfg["secret_key"]:
        raise ValueError(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set in .env"
        )
    return Langfuse(
        public_key=cfg["public_key"],
        secret_key=cfg["secret_key"],
        host=cfg["host"],
    )


def create_langfuse_handler(
    session_id: str | None = None,
    trace_name: str = "analyze_run",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Create a LangChain/LangGraph CallbackHandler for Langfuse tracing."""
    from langfuse.callback import CallbackHandler

    cfg = _langfuse_config()
    if not cfg["public_key"] or not cfg["secret_key"]:
        raise ValueError(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set in .env"
        )
    return CallbackHandler(
        public_key=cfg["public_key"],
        secret_key=cfg["secret_key"],
        host=cfg["host"],
        session_id=session_id,
        trace_name=trace_name,
        tags=tags or [],
        metadata=metadata or {},
    )


def check_langfuse_auth() -> bool:
    """Verify Langfuse credentials via auth_check()."""
    client = get_langfuse_client()
    return bool(client.auth_check())


def send_dummy_trace(name: str = "phase0_smoke_test") -> str:
    """Send a minimal dummy trace to Langfuse and flush it."""
    client = get_langfuse_client()
    trace = client.trace(
        name=name,
        metadata={"environment": os.getenv("APP_ENV", "dev"), "phase": 0},
    )
    client.flush()
    return trace.id


if __name__ == "__main__":
    ok = check_langfuse_auth()
    print(f"Langfuse auth_check: {ok}")
    if not ok:
        raise SystemExit(1)
    trace_id = send_dummy_trace()
    print(f"Dummy trace sent: {trace_id}")
