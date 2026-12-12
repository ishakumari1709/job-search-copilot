"""Unit tests for Phase 1 LLM layer: providers, fallback, retry, and dev cache."""

from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from app import llm


class _DummySchema(BaseModel):
    answer: str


class _RateLimitError(Exception):
    status_code = 429


def test_build_models_skips_missing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    with patch("app.llm.OpenAICompatChatModel") as mock_compat:
        models = llm.build_models()
        assert [name for name, _ in models] == ["gemini", "openrouter"]
        assert mock_compat.call_count == 2


def test_build_models_raises_when_none_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")

    with pytest.raises(RuntimeError, match="No LLM providers configured"):
        llm.build_models()


def test_fallback_chain_triggers_on_primary_failure() -> None:
    def _fail(_: object) -> str:
        raise ValueError("Invalid primary API key")

    def _succeed(_: object) -> str:
        return "fallback-ok"

    chain = llm.build_fallback_chain(
        models=[
            ("groq", RunnableLambda(_fail)),
            ("gemini", RunnableLambda(_succeed)),
        ]
    )
    assert chain.invoke("hello") == "fallback-ok"


def test_rate_limit_triggers_tenacity_retry() -> None:
    attempts = {"count": 0}

    def _flaky(_: object) -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise _RateLimitError("429 Too Many Requests")
        return "recovered"

    with patch("time.sleep", return_value=None):
        result = llm.invoke_with_retry(RunnableLambda(_flaky), "ping")

    assert result == "recovered"
    assert attempts["count"] == 3


def test_dev_cache_hit_and_ci_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    calls = {"count": 0}

    def _model_fn(_: object) -> _DummySchema:
        calls["count"] += 1
        return _DummySchema(answer=f"call-{calls['count']}")

    class _FakeModel:
        def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
            return RunnableLambda(_model_fn)

    monkeypatch.setenv("APP_ENV", "dev")
    with patch("app.llm.build_models", return_value=[("groq", _FakeModel())]):
        first = llm.invoke_llm("test prompt", schema=_DummySchema, attach_langfuse=False)
        second = llm.invoke_llm("test prompt", schema=_DummySchema, attach_langfuse=False)

    assert first.answer == "call-1"
    assert second.answer == "call-1"
    assert calls["count"] == 1

    monkeypatch.setenv("APP_ENV", "ci")
    with patch("app.llm.build_models", return_value=[("groq", _FakeModel())]):
        third = llm.invoke_llm("test prompt", schema=_DummySchema, attach_langfuse=False)

    assert third.answer == "call-2"
    assert calls["count"] == 2
