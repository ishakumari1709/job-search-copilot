"""Unit tests for Phase 0 observability helpers."""

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from app.observability import (
    check_langfuse_auth,
    create_langfuse_handler,
    get_langfuse_client,
)


def test_missing_keys_raise_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    with pytest.raises(ValueError, match="LANGFUSE_PUBLIC_KEY"):
        get_langfuse_client()


def test_check_langfuse_auth_calls_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    mock_client = MagicMock()
    mock_client.auth_check.return_value = True

    with patch("app.observability.Langfuse", return_value=mock_client):
        assert check_langfuse_auth() is True
        mock_client.auth_check.assert_called_once()


def test_create_langfuse_handler_passes_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    fake_module = ModuleType("langfuse.callback")
    mock_handler_cls = MagicMock()
    fake_module.CallbackHandler = mock_handler_cls  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"langfuse.callback": fake_module}):
        create_langfuse_handler(
            session_id="thread-123",
            trace_name="analyze_run",
            tags=["dev"],
            metadata={"prompt_version": "v1"},
        )
        mock_handler_cls.assert_called_once_with(
            public_key="pk-test",
            secret_key="sk-test",
            host="https://cloud.langfuse.com",
            session_id="thread-123",
            trace_name="analyze_run",
            tags=["dev"],
            metadata={"prompt_version": "v1"},
        )
